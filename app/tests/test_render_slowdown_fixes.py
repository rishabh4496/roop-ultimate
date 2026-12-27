"""Regression tests for the 2026-12-27 S1-S4 render slowdown, TRT warmup & VRAM fixes."""
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest


def test_trt_health_exempt_deadline_skips_timeout_but_keeps_validation():
    from roop import trt_health

    replays = []
    before = trt_health.replay_counts().get("test:exempt", 0)

    def slow_good():
        time.sleep(0.05)
        return [np.ones((1, 3), dtype=np.float32)]

    def replay():
        replays.append(1)
        return [np.ones((1, 3), dtype=np.float32)]

    # Inside exempt_deadline(): slow healthy call does NOT trigger CUDA replay.
    with trt_health.exempt_deadline():
        out = trt_health.run_with_cuda_replay("test:exempt", slow_good, replay, timeout=0.01)
    assert float(out[0][0, 0]) == 1.0
    assert replays == []

    # Inside exempt_deadline(): broken output STILL triggers validation + replay.
    with trt_health.exempt_deadline():
        trt_health.run_with_cuda_replay(
            "test:exempt", lambda: [np.zeros((1, 3), dtype=np.float32)], replay, timeout=0.01
        )
    assert len(replays) == 1

    # Outside exempt_deadline(): slow call triggers deadline + replay, and count increments.
    trt_health.run_with_cuda_replay("test:exempt", slow_good, replay, timeout=0.01)
    assert len(replays) == 2
    assert trt_health.replay_counts()["test:exempt"] == before + 2


def test_trt_health_cuda_replay_session_caps_gpu_mem_limit_and_keeps_fp32():
    from roop import trt_health

    captured = {}

    class _FakeSession:
        def get_providers(self):
            return [trt_health.CUDA]

        def disable_fallback(self):
            pass

    def _fake_create(model, providers, tag):
        captured["providers"] = providers
        return _FakeSession()

    with mock.patch("roop.strict_session.create_strictly_accelerated_session", side_effect=_fake_create):
        trt_health.cuda_replay_session(
            "dummy.onnx",
            [(trt_health.TRT, {"device_id": "0"}), (trt_health.CUDA, {"gpu_mem_limit": str(10 * 1024**3), "use_tf32": "1"})],
        )

    opts = dict(captured["providers"])[trt_health.CUDA]
    assert opts["use_tf32"] == "0"
    assert int(opts["gpu_mem_limit"]) == 3 * 1024**3


def test_resnet18_batch_band_pinned_to_one():
    from roop import trt_shape_profile

    assert trt_shape_profile._BATCH_BAND_OVERRIDES.get("resnet18") == (1, 1, 1)


def test_face_ledger_bounds_lost_between_to_consecutive_short_gaps():
    from roop import face_ledger

    S = face_ledger.S
    row = lambda t, s=S.APPLIED_UNVERIFIED: face_ledger.FaceRow(t, 0 if s is S.APPLIED_UNVERIFIED else None, s, "", (), 0.0, 0)
    frames = {
        0: [row(1)],
        1: [],
        2: [],
        3: [row(1)],     # 3-frame gap -> should report frames 1, 2
        10: [],
        50: [],
        200: [row(1)],   # 197-frame gap across cuts -> must NOT spam frames 4..199
    }
    lost = [f for f, r in face_ledger._review_rows(frames) if r.reason == face_ledger.LOST_BETWEEN and r.track == 1]
    assert lost == [1, 2]


def test_safe_bbox_alignment_survives_huge_inverted_and_nonfinite_boxes():
    from roop import face_analyser, visibility_alignment as va

    template = np.array([[38.0, 51.0], [73.0, 51.0], [56.0, 71.0], [41.0, 92.0], [70.0, 92.0]], np.float32)
    kps = np.array([[100.0, 100.0], [200.0, 100.0], [150.0, 150.0], [110.0, 200.0], [190.0, 200.0]], np.float32)

    for bbox in (
        np.array([[-1e6, -1e6], [1e6, 1e6]], np.float32),
        np.array([[900.0, 600.0], [100.0, 100.0]], np.float32),
        np.array([[np.nan, 0.0], [np.inf, 100.0]], np.float32),
    ):
        mat = face_analyser._safe_bbox_alignment(kps, bbox, template, image_shape=(720, 1280, 3))
        assert mat.shape == (2, 3)
        assert np.all(np.isfinite(mat))
        assert va.regularize_alignment(mat) is not None


def test_pipeline_monitor_ignores_passthrough_bursts_once_active_work_seen():
    from roop import pipeline_monitor as pm

    emitted = []
    t = [0.0]

    def clock():
        t[0] += 0.01
        return t[0]

    # Active window: healthy queues with work=1.
    q = {"state": {"input": (4, 4), "output": (0, 4)}}
    mon = pm.PipelineMonitor(10, lambda: q["state"], emit=emitted.append, clock=clock)
    mon.start()
    for _ in range(10):
        mon.frame_done(work=1)
    assert "| OK |" in emitted[-1]

    # Pass-through burst: empty input / full output with work=0 must not trigger starvation.
    q["state"] = {"input": (0, 4), "output": (4, 4)}
    for _ in range(10):
        mon.frame_done(work=0)
    assert "OK (pass-through)" in emitted[-1]
    assert "DECODE-STARVED" not in emitted[-1]
    assert "ENCODER-BOUND" not in emitted[-1]
    summary = mon.finish()
    assert "decode-starved 0%" in summary
    assert "encoder-bound 0%" in summary


def test_aux_canary_memo_hit_reports_cached_and_zero_seconds(tmp_path):
    from roop import aux_canary

    key = "test-memo-key-123"
    orig = aux_canary.CanaryResult("vqfrv2", True, "engine output matches the FP32 reference", None, {"m": 1.0}, 26.3)

    class _Sess:
        def get_providers(self):
            return ["TensorrtExecutionProvider"]

        def get_provider_options(self):
            return {"TensorrtExecutionProvider": {"trt_engine_cache_path": str(tmp_path)}}

    with (
        mock.patch.dict(aux_canary._MEMO, {"verdict:" + key: orig}, clear=False),
        mock.patch.object(aux_canary, "_load_store", return_value={"version": aux_canary.VERSION, "verdicts": {}, "hashes": {}}),
        mock.patch.object(aux_canary, "verdict_key", return_value=(key, [])),
    ):
        res = aux_canary._check_session("vqfrv2", _Sess(), str(tmp_path / "VQFRv2.onnx"), "vqfrv2")

    assert res.passed is True
    assert res.seconds == 0.0
    assert "cached" in res.reason


def test_runtime_scheduler_does_not_repromote_at_82pct_after_critical_vram():
    import os
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from roop import runtime_scheduler as rs, vram_governor
    from roop.runtime_optimizer import RuntimeTuning
    from test_runtime_scheduler import _hardware, _workload

    clock = [1000.0]
    sched = rs.UnifiedRuntimeScheduler(
        _hardware(12.0), _workload(),
        RuntimeTuning(worker_count=4, queue_depth=3, in_flight_frames=4, ram_buffer_mb=1024),
    )
    sched._clock = lambda: clock[0]
    sched._flush_vram_cache = lambda: None

    def step(vram_free_gb, seconds):
        res = {
            "vram_total_gb": 12.0, "vram_free_gb": vram_free_gb,
            "ram_total_gb": 32.0, "ram_available_gb": 20.0,
            "commit_available_gb": 32.0,
        }
        with mock.patch.object(vram_governor, "runtime_step_down", return_value=None), \
             mock.patch.object(vram_governor, "runtime_restore", return_value=None):
            for _ in range(seconds):
                clock[0] += 1.0
                sched._update_admission(res)

    # Cross CRITICAL_FRACTION (95% used -> 0.5 GB free on 12 GB).
    step(0.5, 10)
    assert sched._vram_critical_seen is True
    assert sched.effective_inflight == 1

    # Sitting at 82% used (2.16 GB free) must NOT promote back up after critical pressure.
    step(2.16, 120)
    assert sched.effective_inflight == 1

    # Genuine deep recovery (50% used -> 6.0 GB free) still recovers.
    step(6.0, 60)
    assert sched.effective_inflight > 1


def test_vram_governor_charges_realityux_for_xseg_and_bisenet():
    from roop import vram_governor as vg

    j_xseg = vg.JobSpec(width=1280, height=720, swap_model="hyperswap", enhancer="None",
                        mask_engines=("mask_xseg",), threads=4, detmask_contexts=1)
    j_rux = vg.JobSpec(width=1280, height=720, swap_model="hyperswap", enhancer="None",
                       mask_engines=("mask_realityux",), threads=4, detmask_contexts=1)
    est_xseg = vg.estimate_budget_mb(j_xseg, 1, None)
    est_rux = vg.estimate_budget_mb(j_rux, 1, None)
    assert est_rux["masks"] > est_xseg["masks"]


def test_point_tracker_stops_rollout_at_consumed_anchor_bounds():
    from roop import hard_spans as hs, point_tracker as pt

    tracker = pt.TapNextFaceTubeTracker(320)
    seen_lanes = []

    def fake_run(feed, lanes, first, centres, sides, points, vis, out):
        for order, _ in lanes:
            seen_lanes.append(list(order))
        return True

    tracker._run = fake_run
    # Stretch has padding on BOTH sides: 0..9 before hard(15..25), 31..40 after.
    # Anchors chosen outside hard window: ahead=5, back=35.
    stretch = hs.Stretch(first=0, last=40, hard_first=15, hard_last=25, clear=(5, 35))
    boxes = {f: np.array([10.0, 10.0, 110.0, 110.0]) for f in range(41)}
    seeds = {5: np.zeros((24, 2)), 35: np.zeros((24, 2))}
    quality = {5: 1.0, 35: 1.0}
    res = tracker.track(None, stretch, boxes, seeds, quality)
    assert res is not None
    assert res.anchors == (5, 35)
    # Forward lane must stop at back=35 (NOT stretch.last=40).
    # Backward lane must stop at ahead=5 (NOT stretch.first=0).
    assert seen_lanes == [list(range(5, 36)), list(range(35, 4, -1))]

    # One-sided clear seeds: anchors must stay ordered and neither lane may be empty.
    seen_lanes.clear()
    one_side = hs.Stretch(first=50, last=120, hard_first=50, hard_last=120, clear=(61, 100))
    boxes2 = {f: np.array([10.0, 10.0, 110.0, 110.0]) for f in range(50, 121)}
    seeds2 = {61: np.zeros((24, 2)), 100: np.zeros((24, 2))}
    res2 = tracker.track(None, one_side, boxes2, seeds2, {61: 1.0, 100: 1.0})
    assert res2 is not None
    assert res2.anchors[0] <= res2.anchors[1]
    assert all(len(lane) > 0 for lane in seen_lanes)


def test_window_gray_caches_per_frame():
    import torch
    from roop import shot_feed

    imgs = torch.randint(0, 255, (3, 3, 16, 16), dtype=torch.uint8)
    win = shot_feed.Window(first=10, images=imgs, sharp=np.zeros((3, 8, 8), np.float32), times=np.zeros(3))
    g1 = win.gray(11)
    g2 = win.gray(11)
    assert g1 is g2
    assert g1.shape == (16, 16)
    assert g1.dtype == np.uint8
