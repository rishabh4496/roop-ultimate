"""pytest configuration for both suites (app/tests and tests/).

Markers
-------
gpu   The test needs a CUDA/TensorRT device or the full ML stack (torch,
      onnxruntime, insightface, model files). CI deselects these with
      `-m "not gpu"`; locally they run.

Light profile (ROOP_TEST_LIGHT=1)
---------------------------------
CI has no GPU, no model files and none of the heavy packages installed. With
the profile on, an import of one of those packages -- at module import or
inside a test -- is turned into a *skip* with the reason "needs the ML stack",
so the light subset runs green and the skipped count says how much was not
exercised. A test that imports the stack is also given the `gpu` marker at
collection so `-m "not gpu"` and the profile agree. Nothing is skipped when
the profile is off: a missing package is then a real failure.

Measured 2026-09-22 on the app suite: 92 modules fully light, 145 need the
stack at import, 29 import fine but reach for it in some tests.
"""
from __future__ import annotations

import functools
import importlib.abc
import os
import sys
import warnings

os.environ.setdefault("ROOP_ALLOWED_HOSTS", "testserver")   # Starlette's TestClient (app/api_access.py)

# albumentations phones home at import and prints "A new version is available" on stderr.
# The launchers already opt out (start_react.js, portable/bootstrap.py); a bare `pytest`
# did not, so every run made a network call and a CI log carried a warning nobody can act on.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import pytest

HEAVY_PACKAGES = frozenset({
    "torch", "torchvision", "onnxruntime", "insightface", "cv2", "tensorrt",
    "gradio", "diffusers", "transformers", "timm", "librosa", "skimage",
    "albumentations", "albucore", "pyvirtualcam", "onnx", "nvidia", "pynvml",
    "cupy", "moviepy", "imageio_ffmpeg", "PIL", "numba", "accelerate",   # scipy runs: the 3D-geometry tests need it
})

LIGHT = os.environ.get("ROOP_TEST_LIGHT") == "1"

# Child processes some harnesses spawn (tests/test_benchmark_runner.py) print
# em-dashes; on a Windows console they come out as cp1252 bytes, pytest's fd
# capture decodes them as UTF-8 and every test after the first one errors at
# teardown. UTF-8 for every child fixes the cascade and is a no-op elsewhere.
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "perf: a multi-minute production render (tests/test_performance_regression.py). "
        "Excluded from a bulk run; run it by naming the file or with `-m perf`.")
    config.addinivalue_line(
        "markers",
        "gpu: needs a CUDA/TensorRT device or the full ML stack (torch, onnxruntime, "
        "insightface, model files). CI runs with -m 'not gpu'.")
    if LIGHT and not any(isinstance(f, _HeavyImportSkips) for f in sys.meta_path):
        sys.meta_path.insert(0, _HeavyImportSkips())
    _opt_out_of_ecoqos()


def _opt_out_of_ecoqos():
    """Run the suite at the speed the app runs at, whether or not its window has focus.

    The app opts out of Windows 11 EcoQoS power throttling at startup (roop/keep_awake.py,
    boost_process_priority); a bare pytest did not. Started from a background terminal the suite was
    throttled onto efficiency cores, and the latency guards measured that instead of the code:
    measured 2026-12-12 on the i9-14900K, GPUSCRFDDetector.detect_cuda at 1080p 3.73 ms throttled vs
    1.97 ms opted out (decode 1.30 vs 0.60 ms: 44 small launches, host-bound), so
    test_1080p_latency_on_rtx_4070 and test_ultra_quality's overhead budgets failed while the same
    code passed on 2026-12-09. Only the throttling opt-out: the priority raise is the app's choice
    for a render, not something a 40-minute test run should do to the desktop.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
        kernel32.SetProcessInformation.restype = ctypes.c_int

        class _State(ctypes.Structure):
            _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

        # ProcessPowerThrottling (4); control EXECUTION_SPEED | IGNORE_TIMER_RESOLUTION, state 0 = disabled.
        state = _State(1, 0x1 | 0x4, 0)
        if not kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), 4,
                                              ctypes.cast(ctypes.byref(state), ctypes.c_void_p),
                                              ctypes.sizeof(state)):
            sys.stderr.write(f"[conftest] EcoQoS opt-out failed (error {ctypes.get_last_error()}); "
                             "latency tests may read slow from a background terminal\n")
    except Exception as exc:  # noqa: BLE001 - never break collection over a scheduling hint
        sys.stderr.write(f"[conftest] EcoQoS opt-out skipped: {exc}\n")


class HeavyImportBlocked(ImportError, pytest.skip.Exception):
    """Both an ImportError and a pytest skip.

    Code that guards an optional import (`try: import torch except ImportError`)
    catches this exactly as it would on a machine without the package, so the
    light profile exercises the same degraded paths CI's runners have. An
    UNGUARDED import lets it propagate, and pytest reads it as a skip -- of the
    whole module when raised at import time, of one test otherwise.
    """

    def __init__(self, reason):
        ImportError.__init__(self, reason)
        pytest.skip.Exception.__init__(self, reason, allow_module_level=True)


class _HeavyImportSkips(importlib.abc.MetaPathFinder):
    """In the light profile, importing a heavy package skips instead of failing."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".", 1)[0] not in HEAVY_PACKAGES or name in sys.modules:
            return None
        raise HeavyImportBlocked(f"needs the ML stack ({name}); not available in the light profile")


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    """A test module whose own top-level import hits the blocker is SKIPPED.

    pytest checks ImportError before Skipped when importing a test module, so
    without this the blocked import would be reported as a collection error.
    Only reports whose failure is the blocker are touched; every other
    collection error stays an error.
    """
    outcome = yield
    if not LIGHT:
        return
    report = outcome.get_result()
    if report.outcome != "failed":
        return
    text = str(report.longrepr)
    if "HeavyImportBlocked" not in text:
        return
    reason = next((line.split("HeavyImportBlocked:", 1)[1].strip()
                   for line in text.splitlines() if "HeavyImportBlocked:" in line),
                  "needs the ML stack; not available in the light profile")
    report.outcome = "skipped"
    report.longrepr = (str(getattr(collector, "path", collector.name)), 0, f"Skipped: {reason}")


def _perf_requested(config) -> bool:
    """True when the caller asked for the perf suite: `-m perf`, or a path / node id
    naming a perf module on the command line (`pytest tests/test_performance_regression.py`)."""
    if "perf" in (config.getoption("-m", default="") or ""):
        return True
    return any("test_performance_regression" in str(arg) for arg in config.invocation_params.args)


def pytest_collection_modifyitems(config, items):
    """Explicit `gpu` marks are the contract; in the light profile, tests that
    import the stack at module level never reach here (skipped at import).

    `perf` tests are real multi-minute production renders (tests/test_performance_regression.py:
    ~25 min on the 4070, ~12 GB of RAM). A bulk `pytest` run does not include them; naming
    the file or passing `-m perf` does. They are DESELECTED, not skipped, so a bulk run's
    skip count does not hide them as "passed"."""
    if not _perf_requested(config):
        perf = [item for item in items if item.get_closest_marker("perf")]
        if perf:
            config.hook.pytest_deselected(items=perf)
            items[:] = [item for item in items if not item.get_closest_marker("perf")]
    if not LIGHT:
        return
    for item in items:
        if item.get_closest_marker("gpu"):
            item.add_marker(pytest.mark.skip(reason="gpu-marked test in the light profile"))
        elif any(key in item.nodeid for key in _LIGHT_UNRUNNABLE):
            item.add_marker(pytest.mark.skip(reason="needs OpenCV/torch/GPU probes the light profile does not install; runs in the full suite"))


# -- The app's own queue.json is never a test fixture ---------------------------
# routes_queue persists to app/queue.json on every mutation, and the live backend
# restores that file on its next start. A full run once left three COMPLETED
# "clip.mp4" jobs there: a queue runner thread outlived its test and saved after
# tearDown had put the real path back. Point the module at a session temp file
# before and after every test, so any test that captures QUEUE_FILE in setUp
# captures (and later restores) the temp path, never the real one.
_SESSION_QUEUE_FILE = None


def _redirect_queue_file():
    global _SESSION_QUEUE_FILE
    module = sys.modules.get("routes_queue")
    if module is None:
        return
    real = os.path.join(os.path.dirname(os.path.abspath(module.__file__)), "queue.json")
    norm = lambda path: os.path.normcase(os.path.abspath(path))
    if norm(module.QUEUE_FILE) != norm(real):
        return
    if _SESSION_QUEUE_FILE is None:
        import tempfile
        _SESSION_QUEUE_FILE = os.path.join(tempfile.mkdtemp(prefix="roop_test_queue_"), "queue.json")
    module.QUEUE_FILE = _SESSION_QUEUE_FILE


# The same for the owner's settings: on 2026-12-27 a full run saved app/config.yaml with the CUDA engine in place
# of TensorRT. A save to that one file is dropped and shows up in the warnings summary under the test that made it.
def _protect_real_config():
    module = sys.modules.get("settings")
    save = getattr(getattr(module, "Settings", None), "save", None)
    if save is None or getattr(save, "_keeps_real_config", False):
        return
    norm = lambda path: os.path.normcase(os.path.abspath(path))
    real = norm(os.path.join(os.path.dirname(os.path.abspath(module.__file__)), "config.yaml"))

    @functools.wraps(save)
    def guarded(self):
        if norm(self.config_file) == real:
            warnings.warn("a test tried to save the real app/config.yaml; the save was dropped", stacklevel=2)
            return
        return save(self)

    guarded._keeps_real_config = True
    module.Settings.save = guarded


def pytest_collection_finish(session):
    _redirect_queue_file()
    _protect_real_config()


def pytest_runtest_setup(item):
    _redirect_queue_file()
    _protect_real_config()
    _note_module_start(item)


# -- A GPU test whose weights the strict-free rights gate refuses is SKIPPED, not failed ------------
# The gate (P1A/P1B) is policy, not a defect: it blocks every weight not qualified STRICT_FREE. Such a
# test cannot say anything about the code, so it is reported as skipped WITH the gate's reason (-rs shows
# it). Only `gpu`-marked tests, only those two exact gate messages; set ROOP_OWNER_LOCAL_RIGHTS (see
# roop/artifact_registry.py) to run them against weights the owner approved for this machine;
# face_engine tests also need FACE_ENGINE_MODELS_DIR=<repo>/app/models (their default .cache/models is empty here);
# ROOP_KEEP_RIGHTS_FAILURES=1 keeps them as failures (to see the real message).
_RIGHTS_GATE_TEXT = ("blocked by strict-free artifact admission", "not uniquely admitted for STRICT_FREE use",
                     "is blocked by rights status")
# The light profile has no OpenCV by design; a test that reaches for cv2 PnP there says nothing about the code.
_LIGHT_MISSING_TEXT = ("requires OpenCV PnP",)


# Tests that pass with the full stack (the 9,777-test non-GPU run) but need OpenCV / torch / a real GPU probe the
# light profile deliberately does not install. Named, not pattern-matched, so a new failure still shows up.
_LIGHT_UNRUNNABLE = (
    "test_3dmm_oral_pose_lock.py::test_observed_contact_changes_only_stage_b_articulation",
    "test_3dmm_oral_sync.py::test_contact_cannot_change_stage_a_pose_or_target_shape",
    "test_3dmm_pose_solver.py::",
    "test_stage6_atier_controls.py::Diagnostics::",
    "test_trt_settings_visibility.py::TestTrtSettingsVisibility::test_sub_7gb_tensorrt_capability_state_reflected",
    "test_ui2_readiness_glue.py::Grade::test_sliders_compose_a_cube_that_changes_pixels",
    "test_ui2_readiness_glue.py::Telemetry::test_job_summary_carries_the_four_numbers_and_invents_none",
)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if (report.failed and LIGHT and call.excinfo is not None
            and any(text in str(call.excinfo.value) for text in _LIGHT_MISSING_TEXT)):
        report.outcome = "skipped"
        report.longrepr = (str(item.fspath), item.location[1] or 0, "Skipped: needs OpenCV, which the light profile does not install")
    if (report.failed and not os.environ.get("ROOP_KEEP_RIGHTS_FAILURES")
            and call.excinfo is not None
            and any(text in str(call.excinfo.value) for text in _RIGHTS_GATE_TEXT)):
        report.outcome = "skipped"
        report.longrepr = (str(item.fspath), item.location[1] or 0,
                           "Skipped: model rights gate (strict-free) blocks the weights this test needs; "
                           "owner-level blocker, not a code failure")


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item, nextitem):
    _redirect_queue_file()
    _release_gpu_after_module(item, nextitem)


# -- Model sessions do not outlive the test module that built them ---------------
# The app caches its models process-wide (the analyser pool, roop.core.process_mgr, the
# legacy frame swapper, AdaFace): right for one render after another, wrong for ~8,000
# tests in one process, where each GPU module left its own set behind. Measured
# 2026-12-07 at 3da6972: device memory climbed to 12.2 of 12.3 GB by test ~7,200 (73 live
# ORT sessions, 20.9 GB RSS); past that Windows spills VRAM to host RAM, CUDA calls run
# ~100x slower and the run took hours. So after the last test of a module whose run grew
# device memory, the caches are released the way the app does it at job start.
_GPU_RELEASE_MIN_MB = 192   # below this the module left nothing worth a gc pass
_GPU_RELEASE_TIMEOUT_S = 120
_gpu_state = {"handle": None, "module": None, "start_mb": None}


def _gpu_used_mb():
    if LIGHT:
        return None
    try:
        import pynvml
        if _gpu_state["handle"] is None:
            pynvml.nvmlInit()
            _gpu_state["handle"] = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetMemoryInfo(_gpu_state["handle"]).used / 2 ** 20
    except Exception:  # no NVIDIA driver / no pynvml: nothing to release
        _gpu_state["handle"] = False
        return None


def _note_module_start(item):
    module = str(getattr(item, "path", item.nodeid.split("::")[0]))
    if module != _gpu_state["module"]:
        _gpu_state["module"] = module
        _gpu_state["start_mb"] = _gpu_used_mb() if _gpu_state["handle"] is not False else None


def _release_model_caches():
    core = sys.modules.get("roop.core")
    if core is not None:
        core.release_resources()          # analyser pool, process managers, pools, torch cache
    else:                                 # a module that built the analyser without roop.core
        face_util = sys.modules.get("roop.face_util")
        if face_util is not None:
            face_util.release_face_analyser()
    swapper = sys.modules.get("roop.processors.frame.face_swapper")
    if swapper is not None:
        with swapper.THREAD_LOCK_SWAPPER:
            swapper.FACE_SWAPPER = swapper.FACE_SWAPPER_IO = None
        with swapper.THREAD_LOCK_OCCLUDER:
            swapper.FACE_OCCLUDER = None
    ada = sys.modules.get("roop.recognizer_adaface")
    if ada is not None:
        with ada._lock:
            ada._session = None
    import gc
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _end_adaface_run():
    """AdaFace's per-RUN verdict (`begin_run` -> `_run_active`) is never reset when a run ends:
    the next run's `begin_run` re-decides it. A test module that renders through
    `ProcessMgr.initialize` therefore left it True, and every later test that drives the
    tracking code directly (no initialize) took the AdaFace path with its mock faces. Found
    2026-12-07: 36 tests in test_track_{assignment,crossshot,reid,stitch},
    test_prepass_second_person_recall and test_stage2_range_tracking failed only in full-suite
    order. It needs both halves: `ROOP_ADAFACE=1` exported at collection (test_all_7_inverted
    imports angle_bench, whose config sync exports the user's recognizer) and a render module
    (test_pipeline_3stage_sync_and_fps) running before them."""
    ada = sys.modules.get("roop.recognizer_adaface")
    if ada is not None and getattr(ada, "_run_active", False):
        ada._run_active = False


def _release_gpu_after_module(item, nextitem):
    if nextitem is not None and getattr(nextitem, "path", None) == getattr(item, "path", None):
        return
    _end_adaface_run()
    start = _gpu_state["start_mb"]
    if start is None:
        return
    used = _gpu_used_mb()
    if used is None or used - start < _GPU_RELEASE_MIN_MB:
        return
    import threading
    errors = []

    def run():
        try:
            _release_model_caches()
        except BaseException as exc:  # reported below; a test run must not die on cleanup
            errors.append(exc)

    # release_resources waits for analyser / zero-copy leases: a test that leaked one would
    # block it forever, so it runs on a thread and the run goes on without it.
    worker = threading.Thread(target=run, name="conftest-gpu-release", daemon=True)
    worker.start()
    worker.join(_GPU_RELEASE_TIMEOUT_S)
    if worker.is_alive():
        print(f"\n[conftest] model release after {item.path.name} still blocked after "
              f"{_GPU_RELEASE_TIMEOUT_S} s (a leaked analyser/zero-copy lease?)", file=sys.stderr)
    elif errors:
        print(f"\n[conftest] model release after {item.path.name} failed: {errors[0]!r}",
              file=sys.stderr)
    _gpu_state["start_mb"] = None
