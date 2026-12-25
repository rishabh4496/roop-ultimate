#!/usr/bin/env python3

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False,max_split_size_mb:128"
import socket
import sys
import time

# Armed before anything heavy is imported, so an import-time fetch is refused too.
if __name__ == "__main__" and "--offline" in sys.argv:
    os.environ["ROOP_OFFLINE"] = "1"
# Not under __main__: a multiprocessing spawn child imports this file as __mp_main__.
from roop import offline_guard as _offline_guard
_offline_guard.install()
if __name__ == "__main__":
    # Before the segment-heap relaunch and GPU preflight: no GPU needed, stdout stays JSON.
    if {"--check-assets", "--repair-assets"} & set(sys.argv):
        _repair = "--repair-assets" in sys.argv
        if _repair and os.environ.get("ROOP_OFFLINE") == "1":
            sys.exit("--repair-assets needs the network; remove --offline / ROOP_OFFLINE")
        from roop import model_integrity
        sys.exit(model_integrity.run_asset_check(repair=_repair))

# Windows: run on the segment heap. On the default NT heap a long job's numpy allocations
# (made with the GIL held) slowed Stage 3 from ~27 fps to ~1.6 fps (roop/segment_heap.py).
# Must run before anything imports ctypes/ssl (the relaunched child registers conda's DLLs).
if __name__ == "__main__" and sys.platform == "win32":
    from roop import segment_heap as _segment_heap
    _segment_heap.prepare_child()
    _segment_heap_rc = _segment_heap.relaunch_if_needed(os.path.dirname(os.path.abspath(__file__)))
    if _segment_heap_rc is not None:
        sys.exit(_segment_heap_rc)

if __name__ == "__main__":
    from roop.gpu_identity import pin_chosen_card
    pin_chosen_card(sys.argv)     # after the relaunch above, before anything loads CUDA

import numpy as np


_GPU_DLL_HANDLES = []

# nvidia-*-cu12 wheels put their DLLs in <site-packages>/nvidia/<package>/bin.
# These are the five that onnxruntime-gpu's CUDA/TensorRT providers load
# (cudart, cuBLAS, cuDNN 9, cuRAND, cuFFT); they are listed first, in this order,
# and any other nvidia/*/bin (cusparse, nvrtc, ...) follows.
_NVIDIA_DLL_PACKAGES = ("cuda_runtime", "cublas", "cudnn", "curand", "cufft")


def _gpu_runtime_dirs(search_roots):
    """Existing GPU DLL directories under ``search_roots``, highest priority first.

    Pure path arithmetic: nothing is imported, so no package can load a DLL from
    the wrong place while we are still deciding where the right place is.
    torch/lib leads because it carries a matched CUDA + cuDNN set; a separate
    nvidia-* wheel with the same file names must not shadow half of it.
    """
    found = []
    seen = set()

    def _add(directory):
        key = os.path.normcase(os.path.abspath(directory))
        if key not in seen and os.path.isdir(directory):
            seen.add(key)
            found.append(os.path.abspath(directory))

    for root in search_roots:
        _add(os.path.join(root, "torch", "lib"))
        _add(os.path.join(root, "tensorrt_libs"))
        _add(os.path.join(root, "tensorrt"))
    for root in search_roots:
        nvidia = os.path.join(root, "nvidia")
        for package in _NVIDIA_DLL_PACKAGES:
            _add(os.path.join(nvidia, package, "bin"))
        try:
            others = sorted(os.listdir(nvidia))
        except OSError:
            continue
        for package in others:
            _add(os.path.join(nvidia, package, "bin"))
    return found


def _register_gpu_runtime_dirs():
    """Make the environment's CUDA/cuDNN/TensorRT DLLs loadable on Windows.

    Must run before onnxruntime, insightface, torch or cv2 is imported.
    ``os.add_dll_directory`` covers Python extension modules; onnxruntime loads
    its provider DLLs with the classic search order, which does not consult
    those directories, so they are also prepended to PATH (this also reaches
    child processes). Idempotent; returns the directories it registered.
    """
    dll_dirs = _gpu_runtime_dirs([entry for entry in sys.path if entry])
    if not dll_dirs or not hasattr(os, "add_dll_directory"):
        return []

    for directory in dll_dirs:
        try:
            _GPU_DLL_HANDLES.append(os.add_dll_directory(directory))
        except OSError:
            pass

    ours = {os.path.normcase(directory) for directory in dll_dirs}
    rest = [entry for entry in os.environ.get("PATH", "").split(os.pathsep)
            if entry and os.path.normcase(os.path.abspath(entry)) not in ours]
    os.environ["PATH"] = os.pathsep.join(dll_dirs + rest)
    return dll_dirs


_register_gpu_runtime_dirs()

from roop.degrade import swallowed as _swallowed


def run_preflight_checks():
    from roop.gpu_preflight import get_preflight_result
    from roop.startup_state_machine import (
        StartupPhase,
        get_startup_state_machine,
        execute_boot,
        execute_dependency_preflight,
        execute_dll_runtime_preflight,
        execute_ort_preflight,
        execute_gpu_preflight,
        execute_provider_admission,
    )
    sm = get_startup_state_machine()
    sm.execute_phase(StartupPhase.BOOT, execute_boot)
    sm.execute_phase(StartupPhase.DEPENDENCY_PREFLIGHT, execute_dependency_preflight)
    sm.execute_phase(StartupPhase.DLL_RUNTIME_PREFLIGHT, execute_dll_runtime_preflight)
    sm.execute_phase(StartupPhase.ORT_PREFLIGHT, execute_ort_preflight)
    sm.execute_phase(StartupPhase.GPU_PREFLIGHT, execute_gpu_preflight)
    sm.execute_phase(StartupPhase.PROVIDER_ADMISSION, execute_provider_admission)


if __name__ == "__main__":
    run_preflight_checks()

# Force UTF-8 encoding for standard streams to avoid UnicodeEncodeError on Windows terminals with non-UTF-8 locale
if sys.platform == 'win32':
    try:
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8')
        if hasattr(sys.stderr, 'reconfigure'):
            sys.stderr.reconfigure(encoding='utf-8')
    except Exception as _degrade_error:
        _swallowed("run.py:13", _degrade_error, "fallback continued")
        pass

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
os.environ["AV_LOG_LEVEL"] = "error"
# albumentations asks PyPI whether a newer release exists every time it is imported. A face-swap launch has
# no use for the answer, and the request is a network round trip (and a hang risk offline) on the start-up
# path: 0.70 s -> 0.58 s per import measured on a warm connection. An explicit value still wins.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

# Apply the advanced perf knobs from config.yaml to os.environ BEFORE any roop
# module is imported (ProcessMgr reads ROOP_PROFILE/ROOP_BATCH_SWAP at import
# time). 'auto'/blank means "leave it alone" so the launcher's env and the
# VRAM auto-tuner keep working; an explicit value overrides them.
def _apply_perf_env():
    try:
        with open('config.yaml', 'r') as f:
            content = f.read()
    except FileNotFoundError:
        # Check if default_config.yaml is available to seed the initial environment
        try:
            with open('default_config.yaml', 'r') as f:
                content = f.read()
        except FileNotFoundError:
            return
    except Exception as _degrade_error:
        _swallowed("run.py:28", _degrade_error, "fallback continued")
        return

    try:
        import yaml
        cfg = yaml.safe_load(content) or {}
    except Exception as _degrade_error:
        _swallowed("run.py:28", _degrade_error, "fallback continued")
        return

    # Settings() applies the same profile, but only after the engine has read these variables.
    from settings import apply_hardware_profile, detect_hardware
    cfg = apply_hardware_profile(cfg, detect_hardware())

    # Build a cheap hardware-only profile before importing the model pipeline.
    # This does not create sessions or TensorRT engines.  It only publishes a
    # bounded, provenance-tagged runtime hint for stages that opt into the
    # rollout; explicit config values and explicit environment values win.
    try:
        from roop.runtime_optimizer import RuntimeOptimizer
        _runtime_optimizer = RuntimeOptimizer(settings=cfg)
        _startup_profile = _runtime_optimizer.startup_profile()
        _applied = _runtime_optimizer.apply_environment(_startup_profile, cfg)
        print("[RuntimeOptimizer] startup profile: "
              f"GPU={_startup_profile.hardware.gpu_name or 'none'} "
              f"VRAM={_startup_profile.hardware.vram_total_gb:.1f}GB "
              f"workers={_startup_profile.tuning.worker_count} "
              f"contexts={_startup_profile.tuning.trt_context_count} "
              f"queue={_startup_profile.tuning.queue_depth} "
              f"applied={sorted(_applied)}", flush=True)
    except Exception as exc:
        # The optimizer is advisory at startup.  A missing optional probe must
        # never prevent the established provider/fallback path from launching.
        print(f"[RuntimeOptimizer] startup profile unavailable: {exc}", flush=True)

    # The setting -> ROOP_* mapping is settings.ENV_SETTINGS, applied by
    # settings.apply_env: one implementation shared with the comparison benches,
    # and the same 'an explicit environment value wins' contract as before.
    from settings import apply_env as _apply_env
    _apply_env(cfg, os.environ)


_apply_perf_env()

# Detect and log CPU topology (Intel Hybrid P-cores vs. E-cores)
try:
    from core.cpu_topology import get_cpu_topology
    _topo = get_cpu_topology()
    print(f"[CPUTopology] detected {_topo.total_logical_cores} logical cores: "
          f"{_topo.p_cores_count} P-cores ({_topo.p_logical_threads} threads, mask=0x{_topo.p_mask:x}), "
          f"{_topo.e_cores_count} E-cores ({_topo.e_logical_threads} threads, mask=0x{_topo.e_mask:x}), "
          f"hybrid={'YES' if _topo.is_hybrid else 'NO'}", flush=True)
except Exception as _exc:
    print(f"[CPUTopology] detection failed: {_exc}", flush=True)

# Windows asyncio fixes (Python 3.10 ProactorEventLoop): a peer aborting an
# accept must not close the LISTENING socket, and a pipe closing under a
# transport must not raise from the loop's own callback. Both live in
# roop.win_asyncio_compat so api.run_api applies them on every entry path too.
from roop.win_asyncio_compat import install as _install_win_asyncio_compat
_install_win_asyncio_compat()

from roop import core
from settings import batch_size_arg, apply_execution_batch_size
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--cuda_device_id', type=int, default=0,
                    help='CUDA device index within CUDA_VISIBLE_DEVICES (distributed workers use 0)')
parser.add_argument('--execution-provider', default=None, help='Execution provider override: auto, cpu, cuda, tensorrt, rocm, or dml')
parser.add_argument('--execution-batch-size', dest='execution_batch_size',
                    type=batch_size_arg, default=None,
                    help='cross-frame face-swap batch ceiling (default: auto). 1 disables batching; '
                         'clamped to the worker thread count and free VRAM. Beats config.yaml perf_batch_max')
parser.add_argument('--source', '--source-path', dest='source_reference_path', default=None,
                    help='source image or folder of same-identity reference images')
parser.add_argument('--resume', dest='resume', default=None,
                    help='resume an interrupted job by job_id or project_id')
parser.add_argument('--consent-attested', dest='consent_attested', action='store_true',
                    help='attest that you have project-specific rights and subject consent')
parser.add_argument('--project', dest='project', default=None,
                    help='portable .roop project session to load')
parser.add_argument('--render', action='store_true', default=False,
                    help='render the --project headlessly and exit')
parser.add_argument('--output', dest='output', default=None,
                    help='override the output directory or exact filename for a headless project render')
parser.add_argument('--relink', action='append', default=None, metavar='FILE',
                    help='tell the --project where a moved clip, face or audio file is now; only the same '
                         'content is accepted (repeat for more files)')
parser.add_argument('--export-fcpxml', dest='export_fcpxml', default=None,
                    help='export the --project timeline as Final Cut Pro XML')
parser.add_argument('--export-edl', dest='export_edl', default=None,
                    help='export the --project timeline as a Resolve CMX3600 EDL')
parser.add_argument('--scene-detect', action='store_true', default=False,
                    help='run scene-cut detection before NLE export')
# Headless benchmark. Runs the same engine, scoring and recommendation the
# React panel drives -- the CLI renders the dashboard as text rather than
# computing anything of its own.
parser.add_argument('--benchmark', action='store_true',
                    help='run the hardware benchmark and print the results '
                         'dashboard, then exit without starting the UI')
parser.add_argument('--benchmark-faces', dest='benchmark_faces',
                    choices=['1', '2', 'all'], default='1',
                    help='target face complexity: 1 face, 2 faces, or a crowd')
parser.add_argument('--benchmark-mode', dest='benchmark_mode',
                    choices=['quick', 'full', 'regression'], default='quick',
                    help='quick profile (~30s), full stress and thermal test (~90s), '
                         'or regression: a real 300-frame 1080p render checked '
                         'for fps, VRAM, frame latency and SSIM/PSNR against a baseline')
parser.add_argument('--benchmark-frames', dest='benchmark_frames', type=int, default=300,
                    help='regression: frames in the timed render')
parser.add_argument('--benchmark-clip', dest='benchmark_clip', default=None,
                    help='regression: clip to render (default: a generated 1080p clip)')
parser.add_argument('--benchmark-source', dest='benchmark_source', default=None,
                    help='regression: source face image')
parser.add_argument('--benchmark-threads', dest='benchmark_threads', type=int, default=None,
                    help='regression: worker threads (default: config max_threads)')
parser.add_argument('--benchmark-update-baseline', dest='benchmark_update_baseline',
                    action='store_true',
                    help='regression: record this run as the new baseline')
parser.add_argument('--benchmark-apply', dest='benchmark_apply',
                    action='store_true',
                    help='apply the recommended settings when the run finishes '
                         '(without this the run is saved but nothing changes)')
parser.add_argument('--ui', choices=['react', 'gradio', 'legacy'], default=None,
                    help='UI to launch: react (default for React launcher) or legacy/gradio')
parser.add_argument('--react', action='store_true', default=False,
                    help='force React client mode')
parser.add_argument('--diagnose-runtime', action='store_true', default=False,
                    help='run standalone diagnostic probe and print runtime environment report without launching servers or models')
parser.add_argument('--offline', action='store_true',
                    help='refuse all non-loopback network access (same as ROOP_OFFLINE=1)')
parser.add_argument('--check-assets', action='store_true',
                    help='hash every manifest model, print a JSON report and exit; no network')
parser.add_argument('--repair-assets', action='store_true',
                    help='ONLINE: --check-assets, and fetch missing or corrupt models that are '
                         'rights-admitted')
args = parser.parse_args()
_project_flags = ('render', 'output', 'relink', 'export_fcpxml', 'export_edl', 'scene_detect')
if not getattr(args, 'project', None) and any(getattr(args, flag, None) for flag in _project_flags):
    parser.error('--render, --output, --relink, --export-fcpxml, --export-edl, and --scene-detect require --project')
if getattr(args, 'consent_attested', False) and not getattr(args, 'project', None) and not getattr(args, 'resume', None):
    parser.error('--consent-attested requires --project or --resume')
if getattr(args, 'diagnose_runtime', False):
    from roop.runtime_diagnostics import run_diagnose_runtime
    sys.exit(run_diagnose_runtime())
if apply_execution_batch_size(getattr(args, 'execution_batch_size', None)) is not None:
    print(f"[BatchSwap] --execution-batch-size {args.execution_batch_size}: "
          "cross-frame batch ceiling set from the command line.", flush=True)
if getattr(args, 'react', False) or getattr(args, 'ui', None) == 'react':
    os.environ['ROOP_REACT_CLIENT'] = '1'
elif getattr(args, 'ui', None) in ('gradio', 'legacy'):
    os.environ.pop('ROOP_REACT_CLIENT', None)
from roop import globals
# Normalize to onnxruntime's exact provider names — naive concatenation makes
# 'cudaExecutionProvider' (wrong case), which get_device() and the GPU guard
# would not recognize during the window before ui.main overwrites this.
_PROVIDER_NAMES = {
    'cpu': 'CPUExecutionProvider',
    'cuda': 'CUDAExecutionProvider',
    'tensorrt': 'TensorrtExecutionProvider',
    'rocm': 'ROCMExecutionProvider',
    'dml': 'DmlExecutionProvider',
}
_requested_provider = str(args.execution_provider or '').strip().lower()
if _requested_provider:
    globals.execution_providers = [_PROVIDER_NAMES.get(
        _requested_provider, _requested_provider + 'ExecutionProvider')]

def _run_cli_benchmark(faces: str, mode: str, apply_result: bool) -> int:
    """Delegate to the one shared implementation.

    The renderer lives in roop.benchmark.ui_dashboard so this entry point and
    roop/core.py's `--benchmark` cannot drift into printing different numbers
    for the same run.
    """
    from roop.benchmark.ui_dashboard import run_cli_benchmark
    from update_lock import try_acquire_runtime_lease
    try:
        runtime_lease = try_acquire_runtime_lease()
    except Exception as exc:
        print(f"benchmark refused: updater state could not be verified: {exc}", file=sys.stderr)
        return 2
    if runtime_lease is None:
        print("benchmark refused: update transaction is active or awaiting recovery", file=sys.stderr)
        return 2
    try:
        return run_cli_benchmark(faces=faces, mode=mode, apply_result=apply_result)
    finally:
        runtime_lease.release()


def _announce_react_backend_when_ready(api_thread, api_port):
    """Publish the React URL only after both halves of startup are usable."""
    from roop.startup_state_machine import (
        StartupPhase,
        PhaseStatus,
        get_startup_state_machine,
        execute_api_ready,
        execute_ui_ready,
    )
    sm = get_startup_state_machine()
    api_res = sm.execute_phase(StartupPhase.API_READY, execute_api_ready, api_thread, api_port)
    if api_res.status == PhaseStatus.FATAL:
        return False
    ui_res = sm.execute_phase(StartupPhase.UI_READY, execute_ui_ready, api_port, True)
    return ui_res.status != PhaseStatus.FATAL


if __name__ == '__main__':
    if getattr(args, 'resume', None):
        import project_checkpoint as pc
        target_id = args.resume
        print(f"[Resume] CLI resuming render for job/project: {target_id}", flush=True)
        project_id = None
        record = None
        try:
            record = pc.load(target_id)
            project_id = str(record["id"])
        except Exception:
            for p in pc.list_projects():
                if str(p.get("job_id")) == str(target_id) or str(p.get("id")) == str(target_id):
                    record = p
                    project_id = str(p["id"])
                    break
        if record is not None:
            if not project_id:
                print(f"[Resume] Error: project id is missing for '{target_id}'", file=sys.stderr)
                sys.exit(2)
            os.environ['ROOP_HEADLESS_PROJECT'] = '1'
            from roop.project_render import core_argv_for_resume
            sys.argv = core_argv_for_resume(sys.argv, project_id)
            core.run()
            raise SystemExit(0)
        else:
            print(f"[Resume] Error: Could not locate project record for '{target_id}'", flush=True)
            sys.exit(1)
    if getattr(args, 'benchmark', False) and args.benchmark_mode == 'regression':
        from roop.benchmark.regression import run_regression_from_args
        from update_lock import try_acquire_runtime_lease
        runtime_lease = try_acquire_runtime_lease()
        if runtime_lease is None:
            print("benchmark refused: update transaction is active or awaiting recovery", file=sys.stderr)
            sys.exit(2)
        try:
            sys.exit(run_regression_from_args(args))
        finally:
            runtime_lease.release()
    if getattr(args, 'benchmark', False):
        import time
        sys.exit(_run_cli_benchmark(args.benchmark_faces, args.benchmark_mode,
                                    args.benchmark_apply))

    if getattr(args, 'project', None) and (
            getattr(args, 'render', False) or getattr(args, 'export_fcpxml', None)
            or getattr(args, 'export_edl', None) or getattr(args, 'scene_detect', False)):
        # Project execution is dispatched by core after provider admission so
        # the headless path uses the same model/runtime initialization as the UI.
        os.environ['ROOP_HEADLESS_PROJECT'] = '1'

    if getattr(args, 'project', None) and (
            getattr(args, 'render', False) or getattr(args, 'export_fcpxml', None)
            or getattr(args, 'export_edl', None) or getattr(args, 'scene_detect', False)):
        # The core project dispatcher owns the headless lifecycle. Do not start
        # the HTTP daemon or a UI thread for a non-interactive render/export.
        core.run()
        raise SystemExit(0)

    # Opt out of Windows background throttling (EcoQoS) and raise process
    # priority so analysis/processing speed is identical whether the app
    # window is foreground or covered by other windows.
    from roop import keep_awake
    keep_awake.boost_process_priority()

    import threading
    from api import run_api
    api_thread = threading.Thread(target=run_api, daemon=True)
    api_thread.start()
    # Pinokio's launcher waits for a concrete loopback URL before advancing
    # to the React shell.  API_READY is deliberately announced after
    # core.run() returns from CONFIG_LOAD and MODEL_RUNTIME_INIT.  Publishing
    # it from a concurrent thread here races the transactional state machine
    # and attempts API_READY while those required phases are still pending.
    api_port = int(os.environ.get("ROOP_API_PORT", "8001"))
    if os.environ.get("ROOP_REACT_CLIENT") != "1":
        # Preserve the legacy launcher's existing URL capture behavior. Its
        # actual Gradio URL is emitted later by ui/main.py, so do not print
        # a web address here.
        print(f"[Backend] API daemon running on port {api_port}", flush=True)

    core.run()

    # core.run() launches the legacy Gradio UI and blocks in ITS OWN loop.  The
    # API above is a DAEMON thread, so it dies the instant this process exits --
    # which is the moment core.run() returns.
    #
    # For a React client that coupling is a live outage, and it was observed as
    # one: a second launcher instance collided on the Gradio port (both React
    # launchers derive it as ROOP_API_PORT + 2), ui/main.py CAUGHT the
    # "When localhost is not accessible, a shareable link must be created"
    # error, set run_server = False, closed the UI and RETURNED NORMALLY.  The
    # backend had already logged "[Backend] listening on 127.0.0.1:42003"
    # successfully; run.py then fell off the end of __main__ and took it down,
    # and the React UI showed ECONNREFUSED on every poll.
    #
    # Note the failure returns rather than raising, so wrapping core.run() in
    # try/except does NOT catch this -- the return itself has to be handled.
    #
    # Gradio is incidental to the React clients; they speak only to the API.  So
    # when a React launcher started us, outlive Gradio and keep serving.  The
    # legacy launcher is unchanged: there Gradio IS the application, and its
    # shutdown should still end the process.
    if os.environ.get("ROOP_REACT_CLIENT") == "1" and api_thread.is_alive():
        if not _announce_react_backend_when_ready(api_thread, api_port):
            sys.exit(1)
        print(f"[Backend] API daemon running on port {api_port} "
              f"- stop this script in Pinokio to shut it down.", flush=True)
        # Repeat the share banner here, after the model-loading output, so the
        # token is the last thing on the Pinokio terminal, not buried above it.
        import api_access as _api_access
        if _api_access.get_policy().share:
            print(_api_access.get_policy().banner(api_port), flush=True)
        try:
            while api_thread.is_alive():
                api_thread.join(timeout=1.0)
        except KeyboardInterrupt:
            print("[Backend] interrupted; shutting down.", flush=True)
