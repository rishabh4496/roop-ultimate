"""The stage status shown during lazy TensorRT warmup is observable around the call."""

from __future__ import annotations

from roop import pipeline_status, predictor, trt_console


def test_warmup_status_starts_before_build_and_reports_cache_receipt(monkeypatch):
    events = []
    snapshots = iter(({}, {"engine": (10, 20)}))

    monkeypatch.setattr(trt_console, "attach", lambda: events.append(("attach",)))
    monkeypatch.setattr(
        pipeline_status, "session_trt_info",
        lambda session: {"precision": "FP16", "cache_path": "fake-cache"},
    )
    monkeypatch.setattr(pipeline_status, "engine_cache_files", lambda path: next(snapshots))
    monkeypatch.setattr(
        pipeline_status, "begin",
        lambda kind, **info: events.append(("begin", kind, info)) or 17,
    )
    monkeypatch.setattr(
        pipeline_status, "end",
        lambda token, **info: events.append(("end", token, info)),
    )

    result = predictor.warmup_with_status(object(), "swapper batch 7", lambda: events.append(("run",)) or 42)

    assert result == 42
    assert [event[0] for event in events] == ["attach", "begin", "run", "end"]
    assert events[1][1] == pipeline_status.STAGE_COMPILING_TRT
    assert events[1][2]["model"] == "swapper batch 7"
    assert events[3][1] == 17
    assert events[3][2] == {"ok": True, "cache_hit": False}
