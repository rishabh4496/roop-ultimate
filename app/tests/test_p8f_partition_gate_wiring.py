"""P8F wiring: plan_chunks must refuse any chunk plan that is not one contiguous partition of its frame window.

Real planner (dist.plan_chunks) runs against a fake ffprobe packet list so no ffmpeg is needed. Valid plans must pass
the gate; corruption is injected by wrapping dist.Chunk (the planner's own constructor) and must be refused by
plan_chunks itself.
"""
import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roop import distributed_render as dist  # noqa: E402
from roop.segment_commit import check_partition  # noqa: E402

RATE = 20


def _fake_probe(n_frames, gop):
    packets = [{"pts_time": f"{i / RATE:.6f}", "flags": "K_" if i % gop == 0 else "__", "data_hash": f"h{i}"}
               for i in range(n_frames)]
    doc = {"streams": [{"codec_name": "h264", "avg_frame_rate": f"{RATE}/1"}], "packets": packets}
    return lambda *a, **k: doc


def _windows(chunks):
    return [(c.start_frame, c.end_frame) for c in chunks]


@pytest.mark.parametrize("n_frames,gop", [(1, 1), (2, 1), (7, 3), (10, 10), (11, 10), (29, 5), (100, 10), (101, 10)])
@pytest.mark.parametrize("n_chunks", [None, 1, 2, 3, 7, 50])
def test_valid_plans_pass_the_gate(monkeypatch, n_frames, gop, n_chunks):
    monkeypatch.setattr(dist, "_probe", _fake_probe(n_frames, gop))
    if n_chunks is None:
        chunks, _, _ = dist.plan_chunks("unused", target_seconds=0.25, n_chunks=None)
    else:
        chunks, _, _ = dist.plan_chunks("unused", None, n_chunks=n_chunks)
    windows = _windows(chunks)
    assert windows[0][0] == 0 and windows[-1][1] == n_frames
    assert check_partition(0, n_frames, windows) == (True, "ok")


def test_one_frame_and_remainder_chunks_pass(monkeypatch):
    monkeypatch.setattr(dist, "_probe", _fake_probe(1, 1))
    chunks, _, _ = dist.plan_chunks("unused", None, n_chunks=4)
    assert _windows(chunks) == [(0, 1)]
    monkeypatch.setattr(dist, "_probe", _fake_probe(23, 10))  # remainder: GOP tail of 3 frames
    chunks, _, _ = dist.plan_chunks("unused", None, n_chunks=3)
    assert _windows(chunks)[-1][1] == 23
    assert check_partition(0, 23, _windows(chunks))[0]


def test_trimmed_window_and_halo_pass(monkeypatch):
    monkeypatch.setattr(dist, "_probe", _fake_probe(60, 10))
    chunks, _, _ = dist.plan_chunks("unused", None, frame_start=10, frame_end=50, n_chunks=3, halo=4)
    assert check_partition(10, 50, _windows(chunks)) == (True, "ok")


@pytest.mark.parametrize("mode,n_chunks", [("gap", 3), ("overlap", 3), ("short", 3), ("short", 1)])
def test_corrupted_plan_is_refused_by_plan_chunks(monkeypatch, mode, n_chunks):
    monkeypatch.setattr(dist, "_probe", _fake_probe(30, 10))
    real_chunk = dist.Chunk
    last = n_chunks - 1

    def corrupting_chunk(index, a, b, *rest):
        if mode == "gap" and index == 1:
            a += 1            # chunk 1 starts one frame late: hole after chunk 0
        elif mode == "overlap" and index == 1:
            a -= 1            # chunk 1 starts one frame early: overlaps chunk 0
        elif mode == "short" and index == last:
            b -= 1            # final chunk stops one frame short of the window
        return real_chunk(index, a, b, *rest)

    monkeypatch.setattr(dist, "Chunk", corrupting_chunk)
    with pytest.raises(ValueError, match="not a partition"):
        dist.plan_chunks("unused", None, n_chunks=n_chunks)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
