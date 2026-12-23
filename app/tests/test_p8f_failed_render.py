"""P8F: a render in which the card failed on every picture is a failed job, not a finished one."""
import os
import shutil
import subprocess
import sys
import threading
import types
from collections import Counter

import cv2
import numpy as np
import pytest

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (APP, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roop import finalize_output, procmgr_runtime as rt  # noqa: E402
from roop.ffmpeg_path import ffmpeg_binary  # noqa: E402


@pytest.fixture
def audit(monkeypatch):
    counts, seen = Counter(), [0]
    monkeypatch.setattr(rt, "_audit", counts)
    monkeypatch.setattr(rt, "_audit_frames", seen)

    def fill(frames, failures):
        seen[0] = frames
        for _ in range(failures):
            rt.audit_frame_failed(ValueError("cuDNN error"))
    return fill


@pytest.mark.parametrize("frames, failures, expected, refused", [
    (150, 150, 150, True),
    (150, 149, 150, False),
    (150, 0, 150, False),
    (0, 150, 150, True),        # each failed before a face was looked for
    (0, 3, 150, False),         # nothing says the other 147 failed
    (40, 40, 150, True),        # the other 110 had nobody in them
])
def test_only_a_render_that_swapped_nothing_is_refused(audit, frames, failures, expected, refused):
    audit(frames, failures)
    reason = rt.audit_all_failed(expected)
    assert bool(reason) is refused
    assert not refused or ("cuDNN error" in reason and "original" in reason)


def test_the_refused_video_is_kept_and_never_resumed_as_finished(tmp_path):
    temp = tmp_path / "clip__temp.mp4"
    temp.write_bytes(b"video")
    listed = tmp_path / "clip__temp.mp4.ab12.resume.json"
    listed.write_text('{"segments": [{"file": "clip__temp.mp4"}]}')
    result = finalize_output.refused(str(temp), str(tmp_path / "clip.mp4"), "every frame failed")
    assert result["ok"] is False and result["problems"] == ["every frame failed"]
    assert result["kept_intermediate"] == str(temp) and temp.exists()
    assert not listed.exists(), "a resume would publish the untouched video"


@pytest.fixture
def job(tmp_path, monkeypatch, audit):
    """core.batch_process with a stand-in for the engine: `run(files, failures)` fails on that many pictures."""
    from roop import core
    import roop.globals as g
    out = tmp_path / "out"
    out.mkdir()
    said = []
    for name, value in (("output_path", str(out)), ("processing", True), ("keep_frames", False), ("skip_audio", True),
                        ("mask_per_frame", {}), ("CFG", types.SimpleNamespace(
                            output_video_format="mp4", output_image_format="png", output_template="{file}",
                            synthetic_label=False))):
        monkeypatch.setattr(g, name, value, raising=False)
    monkeypatch.setattr(core, "ensure_video_encoder", lambda: True)
    monkeypatch.setattr(core, "release_resources", lambda: None)
    monkeypatch.setattr(core, "update_status", said.append)
    monkeypatch.setattr(core, "_dashboard_begin", lambda *a, **k: None)
    monkeypatch.setattr(core, "_clear_terminal_for_new_run", lambda: None)

    def run(files, failures):
        def photos(sources, targets, threads):
            audit(len(sources), failures)
            for source, target in zip(sources, targets):
                shutil.copyfile(source, target)

        def video(method, source, target, first, last, *rest):
            audit(last - first, failures)
            shutil.copyfile(source, target)
        monkeypatch.setattr(core, "process_mgr", types.SimpleNamespace(run_batch=photos, run_batch_inmem=video))
        core.batch_process("File", [core.ProcessEntry(str(f), 0, 0, 0) for f in files], True, defer_provenance=True)
        return types.SimpleNamespace(files=sorted(p.name for p in out.iterdir()), said="\n".join(map(str, said)),
                                     bad=[f["problems"][0] for f in g.last_finalize if not f["ok"]],
                                     notes=list(g.last_needs_review))
    return run


@pytest.fixture
def photos(tmp_path):
    made = [tmp_path / f"photo{i}.png" for i in range(3)]
    for path in made:
        cv2.imwrite(str(path), np.full((32, 32, 3), 90, np.uint8))
    return made


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.mp4"
    subprocess.run([ffmpeg_binary(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=30", "-frames:v", "30",
                    "-c:v", "libx264", str(path)], check=True)
    return path


def test_photos_that_all_failed_are_a_failed_job_without_results(job, photos):
    result = job(photos, 3)
    assert len(result.bad) == 1 and "all 3" in result.bad[0]
    assert result.files == [], "an untouched copy looks like a result"
    assert all(photo.exists() for photo in photos)


def test_one_failed_photo_is_named_in_the_job_log(job, photos):
    result = job(photos, 1)
    assert result.bad == [] and len(result.files) == 3
    assert ["1 picture(s)" in note for note in result.notes] == [True]


def test_a_video_that_failed_on_every_frame_is_a_failed_job(job, clip):
    result = job([clip], 30)
    assert len(result.bad) == 1 and "all 30" in result.bad[0]
    assert result.files == ["clip__temp.mp4"], "kept to look at, not under a result's name"


@pytest.mark.parametrize("frame_folder", [False, True])
def test_a_video_that_was_never_written_is_a_failed_job(job, clip, monkeypatch, frame_folder):
    """Among several videos of one job, the missing one used to go unnoticed: the others made it "finished"."""
    from roop import core
    import roop.globals as g
    if frame_folder:
        monkeypatch.setattr(g, "keep_frames", True)
        monkeypatch.setattr(core.ffmpeg, "extract_frames", lambda *a: False)
        monkeypatch.setattr(core.util, "get_temp_frame_paths", lambda name: [])
        monkeypatch.setattr(core.util, "create_temp", lambda name: None)
    else:
        monkeypatch.setattr(shutil, "copyfile", lambda *a: None)
    result = job([clip], 0)
    assert result.files == [] and len(result.bad) == 1 and "clip.mp4" in result.bad[0]


def test_a_job_shorter_than_a_clock_tick_still_finishes(job, clip, monkeypatch):
    from roop import core
    monkeypatch.setattr(core, "time", lambda: 1000.0)
    assert job([clip], 0).files == ["clip.mp4"]


def test_a_video_with_one_failed_frame_is_finished_and_says_so(job, clip):
    result = job([clip], 1)
    assert result.bad == [], result.said
    assert result.files == ["clip.mp4"] and ["1 picture(s)" in note for note in result.notes] == [True]


def test_a_frame_without_a_result_ends_the_render_instead_of_hanging_it():
    from test_p8b_admission import scheduler
    frames, written, ended = iter(range(40)), [], []

    def run():
        try:
            scheduler().run(lambda: next(frames, None), lambda frame, index: None if index == 3 else frame,
                            lambda frame, index: written.append(index))
        except RuntimeError as exc:
            ended.append(str(exc))
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(20)
    assert not thread.is_alive() and ended == ["frame 3 was processed without a result"]
    assert written == sorted(written) and set(written) <= {0, 1, 2}


def test_an_unknown_picture_filter_is_named():
    from roop.processors.Frame_Filter import Frame_Filter
    made = Frame_Filter()
    made.Initialize({"devicename": "cpu", "subtype": "nonsense"})
    with pytest.raises(ValueError, match="nonsense"):
        made.Run(None)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
