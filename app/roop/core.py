from roop.degrade import swallowed as _swallowed
#!/usr/bin/env python3

import os
# Must be configured before importing torch so the CUDA caching allocator sees it.
#
# expandable_segments is OFF so torch never competes with TensorRT's virtual-memory buffers
# (nvinfer1 StdVirtualMemoryBufferImpl::resizePhysical, `Cuda Driver (invalid argument)`) for
# cuMemCreate handles on WDDM.  UNMEASURED as a fix for that error: PyTorch 2.7 on Windows does
# not implement expandable segments at all (it prints "expandable_segments not supported on
# this platform" and stays on the native allocator, checked 2026-10-23), so here the key only
# keeps the setting off if a later torch adds the support.  max_split_size_mb=128 is the part
# that takes effect: blocks above 128 MB are not split for small requests.
# An operator's own PYTORCH_CUDA_ALLOC_CONF is respected.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False,max_split_size_mb:128"

import sys
import shutil
import threading as _threading
from collections import deque as _deque
import time as _time
# single thread doubles cuda performance - needs to be set before torch import
if any(arg.startswith('--execution-provider') for arg in sys.argv):
    os.environ['OMP_NUM_THREADS'] = '1'

import warnings
from typing import List, Dict, Any, Optional, Union, Tuple
from dataclasses import dataclass, asdict
import numpy as np
import platform
import signal
import torch


def _configure_torch_cuda_acceleration() -> None:
    """Enable stable Tensor Core defaults for the desktop CUDA profile.

    TF32 applies to PyTorch matmul/convolution kernels only; ONNX Runtime has
    its own CUDA EP setting.  Keep the sub-7 GB profile unchanged and require
    Ampere-or-newer Tensor Cores, so CPU, MPS, and older CUDA installations
    retain their established numerical behavior.
    """
    try:
        if not torch.cuda.is_available():
            return
        device_id = int(os.environ.get('ROOP_CUDA_DEVICE_ID', '0'))
        if torch.cuda.get_device_capability(device_id) < (8, 0):
            return
        total_memory = torch.cuda.get_device_properties(device_id).total_memory
        if total_memory < 10 * 1024 ** 3:
            return
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # NOT `cudnn.benchmark = True` (this line used to set it). Measured 2026-10-03 on the
        # RTX 4070, compositing engine CUDA path, 48 DIFFERENT ROI sizes (a face that moves and
        # scales): 17.7 ms/call with it off, 456 ms/call with it on single-threaded and 485
        # ms/call at 8 threads (7.5 off): it autotunes on every new shape. For ONE repeated shape
        # it bought nothing (17.4 vs 17.5 ms; the GPEN 256 Pro GPU filter, fixed shape, 1.6 vs
        # 1.6 ms). It also made results depend on the thread: PyTorch's cuDNN benchmark cache is
        # thread-local, so each worker autotunes alone and can pick a different algorithm, and
        # the same input came back one level different on ~4 pixels (430 of 960 concurrent
        # calls differed from the single-thread result once core was imported).
        torch.backends.cudnn.benchmark = False
    except Exception as _degrade_error:
        # Backend selection remains functional even if a CUDA runtime is only
        # partially initialised at import time.
        _swallowed("roop/core.py:46", _degrade_error, "fallback continued")
        pass


_configure_torch_cuda_acceleration()

import onnxruntime as ort
from roop.ort_support import available_providers as _ort_providers
# Module level: a broken onnxruntime must not raise during import.
available_providers = _ort_providers()
print("Available ONNX providers at startup:", available_providers)  # Debug

import pathlib
import argparse

from time import time
from roop.utilities import print_cuda_info
import roop.globals
import roop.metadata
import roop.utilities as util
import roop.util_ffmpeg as ffmpeg
import ui.main as main
from settings import Settings
from roop.face_util import extract_face_images
from roop.ProcessEntry import ProcessEntry
from roop.ProcessMgr import ProcessMgr
from roop.ProcessOptions import ProcessOptions
from roop.capturer import get_video_frame_total, release_video
from roop.backend_manager import (resolve_provider_names, diagnostic_report,
                                  cache_namespace, trt_tuning_namespace)
from roop.render_guard import check_render_gpu_headroom


clip_text = None

call_display_ui = None


def _remove_file_retry(path, attempts=5, delay=0.3):
    for i in range(attempts):
        try:
            os.remove(path)
            return
        except FileNotFoundError:
            return  # already gone — nothing to do
        except PermissionError:
            if i < attempts - 1:
                _time.sleep(delay)
    print(f'[Warning] Could not delete temp file after {attempts} attempts: {path}')

process_mgr = None
_preview_process_mgr = None   # dedicated instance for live_swap — never shared with batch
# live_swap re-initializes the shared _preview_process_mgr on every call (releasing
# and rebuilding processors), so overlapping /api/preview requests — e.g. the
# enhancer comparison grid firing while a regular preview is in flight — release
# ONNX sessions out from under a running inference (NoneType io_binding crashes,
# NaN → black face output). All preview swaps must run one at a time.
_preview_lock = _threading.Lock()


# NOTE: upstream deleted the module-level `torch` name here on ROCm. That freed
# nothing (the module stays in sys.modules) and left every later `torch.` in this
# file raising NameError on an AMD/ROCm install — inert on NVIDIA, fatal there.
warnings.filterwarnings('ignore', category=FutureWarning, module='insightface')
warnings.filterwarnings('ignore', category=UserWarning, module='torchvision')


def parse_args() -> None:
    signal.signal(signal.SIGINT, lambda signal_number, frame: destroy())
    # Windows: also finalize the video if the console is closed via the X button
    # (that path never raises SIGINT, so the handler above wouldn't fire).
    install_console_close_handler()
    roop.globals.headless = False

    program = argparse.ArgumentParser(formatter_class=lambda prog: argparse.HelpFormatter(prog, max_help_position=100))
    program.add_argument('--server_share', help='Public server', dest='server_share', action='store_true', default=False)
    program.add_argument('--cuda_device_id', help='Index of the cuda gpu to use', dest='cuda_device_id', type=int, default=0)
    # run.py exposes this override too.  Keep the second parse in sync: run.py
    # parses the launcher arguments before calling core.run(), and core.run()
    # parses them again before ui.main resolves the actual provider chain.
    program.add_argument('--execution-provider', help='Execution provider override: auto, cpu, cuda, tensorrt, rocm, or dml', dest='execution_provider', default=None)
    # run.py parses and applies this one; it is declared here too because
    # core.run() re-parses the same argv and would otherwise reject it.
    from settings import batch_size_arg
    program.add_argument('--execution-batch-size', help='Cross-frame face-swap batch ceiling (default: auto; 1 disables)', dest='execution_batch_size', type=batch_size_arg, default=None)
    program.add_argument('--enable-occlusion-mask', help='Enable foreground occlusion masking', dest='enable_occlusion_mask', action='store_true', default=True)
    program.add_argument('--disable-occlusion-mask', help='Disable foreground occlusion masking', dest='enable_occlusion_mask', action='store_false')
    program.add_argument('--detector-scale-pyramid', help='Multi-scale detector pyramid levels (e.g. "0.5,0.75,1.0", "auto", or "none")', dest='detector_scale_pyramid', default=None)
    # Benchmark mode. The same engine, scoring and recommendation the UI
    # drives -- the CLI renders the dashboard as text rather than computing
    # anything of its own. run.py carries the same four flags for the React
    # launcher's entry point; both resolve through roop.benchmark.ui_dashboard,
    # so they cannot disagree.
    program.add_argument('--benchmark', help='Run the hardware benchmark and print the results dashboard, then exit', dest='benchmark', action='store_true', default=False)
    program.add_argument('--benchmark-faces', help='Target face complexity for the benchmark', dest='benchmark_faces', choices=['1', '2', 'all'], default='1')
    program.add_argument('--benchmark-mode', help='Benchmark duration: quick (~30s) or full stress and thermal (~90s)', dest='benchmark_mode', choices=['quick', 'full', 'regression'], default='quick')
    program.add_argument('--benchmark-frames', help='Regression benchmark: frames in the timed render', dest='benchmark_frames', type=int, default=300)
    program.add_argument('--benchmark-clip', help='Regression benchmark: clip to render', dest='benchmark_clip', default=None)
    program.add_argument('--benchmark-source', help='Regression benchmark: source face image', dest='benchmark_source', default=None)
    program.add_argument('--benchmark-threads', help='Regression benchmark: worker threads', dest='benchmark_threads', type=int, default=None)
    program.add_argument('--benchmark-update-baseline', help='Regression benchmark: record this run as the new baseline', dest='benchmark_update_baseline', action='store_true', default=False)
    program.add_argument('--benchmark-apply', help='Apply the recommended settings when the benchmark finishes', dest='benchmark_apply', action='store_true', default=False)
    program.add_argument('--source', '--source-path', dest='source_reference_path', default=None,
                         help='Source image or folder of same-identity reference images')
    program.add_argument('--project', dest='project', default=None,
                         help='Portable .roop project session to load')
    program.add_argument('--consent-attested', dest='consent_attested', action='store_true',
                         help='Attest project-specific rights and subject consent for CLI operations')
    program.add_argument('--resume-project', dest='resume_project', action='store_true',
                         help=argparse.SUPPRESS)
    program.add_argument('--render', action='store_true', default=False,
                         help='Render the --project headlessly and exit')
    program.add_argument('--output', dest='output', default=None,
                         help='Override the output directory or exact filename for a headless project render')
    program.add_argument('--relink', action='append', default=None, metavar='FILE',
                         help='Where a moved clip, face or audio file of the --project is now')
    program.add_argument('--export-fcpxml', dest='export_fcpxml', default=None,
                         help='Export the --project timeline as Final Cut Pro XML')
    program.add_argument('--export-edl', dest='export_edl', default=None,
                         help='Export the --project timeline as a Resolve CMX3600 EDL')
    program.add_argument('--scene-detect', action='store_true', default=False,
                         help='Run scene-cut detection before NLE export')
    program.add_argument('--ui', choices=['react', 'gradio', 'legacy'], default=None,
                         help='UI to launch: react (default for React launcher) or legacy/gradio')
    program.add_argument('--react', action='store_true', default=False,
                         help='Force React client mode')
    program.add_argument('--offline', action='store_true',
                         help='Refuse all non-loopback network access (same as ROOP_OFFLINE=1)')
    roop.globals.startup_args = program.parse_args()
    from settings import apply_execution_batch_size
    apply_execution_batch_size(getattr(roop.globals.startup_args, 'execution_batch_size', None))
    project_flags = ("render", "output", "export_fcpxml", "export_edl", "scene_detect")
    if not getattr(roop.globals.startup_args, "project", None) and any(
            getattr(roop.globals.startup_args, flag, None) for flag in project_flags):
        program.error("--render, --output, --export-fcpxml, --export-edl, and --scene-detect require --project")
    if (getattr(roop.globals.startup_args, "consent_attested", False)
            and not getattr(roop.globals.startup_args, "project", None)):
        program.error("--consent-attested requires --project")
    if getattr(roop.globals.startup_args, 'react', False) or getattr(roop.globals.startup_args, 'ui', None) == 'react':
        os.environ['ROOP_REACT_CLIENT'] = '1'
    elif getattr(roop.globals.startup_args, 'ui', None) in ('gradio', 'legacy'):
        os.environ.pop('ROOP_REACT_CLIENT', None)
    if hasattr(roop.globals.startup_args, 'enable_occlusion_mask') and roop.globals.startup_args.enable_occlusion_mask is not None:
        roop.globals.enable_occlusion_mask = roop.globals.startup_args.enable_occlusion_mask
    if hasattr(roop.globals.startup_args, 'detector_scale_pyramid') and roop.globals.startup_args.detector_scale_pyramid is not None:
        roop.globals.detector_scale_pyramid = roop.globals.startup_args.detector_scale_pyramid
    # Always enable all processors when using GUI
    roop.globals.frame_processors = ['face_swapper', 'face_enhancer']


def apply_provider_override(cfg):
    """Apply an explicit launcher provider without changing saved config.

    ``run.py`` has its own argument parser because it also owns the backend
    thread.  ``core.run`` parses the same argv again, so an override must be
    accepted here and copied into the in-memory Settings object before
    ``ui.main`` builds ONNX Runtime's provider chain.  Without this, the
    documented ``run.py --execution-provider cpu`` command either failed on
    the second parser or silently continued using config.yaml's provider.
    """
    requested = getattr(getattr(roop.globals, 'startup_args', None),
                        'execution_provider', None)
    requested = str(requested or '').strip().lower()
    if requested:
        cfg.provider = requested
    return cfg


def encode_execution_providers(execution_providers: List[str]) -> List[str]:
    return [execution_provider.replace('ExecutionProvider', '').lower() for execution_provider in execution_providers]


_DEFAULT_CUDA_MEM_LIMIT = 10 * 1024 * 1024 * 1024
_logged_cuda_options = set()


def _log_cuda_options_once(cuda_opts: dict) -> None:
    """Print the resolved CUDA EP options the first time each distinct set is built."""
    key = tuple(sorted(cuda_opts.items()))
    if key in _logged_cuda_options:
        return
    _logged_cuda_options.add(key)
    shown = dict(cuda_opts)
    if isinstance(shown.get('gpu_mem_limit'), int):
        shown['gpu_mem_limit'] = '%.1f GiB' % (shown['gpu_mem_limit'] / (1024 ** 3))
    print('[Provider] CUDAExecutionProvider options: %s' % shown)


def decode_execution_providers(execution_providers: List[str]) -> List[str]:
    import onnxruntime
    try:
        import cv2 as _cv2
        _cv2.setNumThreads(1)
    except Exception as _degrade_error:
        _swallowed("roop/core.py:154", _degrade_error, "fallback continued")
        pass

    # Resolve through one capability-aware hierarchy.  This prevents a CUDA or
    # TensorRT provider that is merely listed by ORT from becoming the sole
    # backend and failing later inside a model session.  CPU remains an ordered
    # fallback for every GPU hierarchy.
    from roop.backend_manager import canonical_provider_decision
    decision = canonical_provider_decision(
        execution_providers[0] if execution_providers else 'cpu',
        getattr(roop.globals, 'cuda_device_id', 0))
    list_providers = list(decision.active_chain)
    
    try:
        for i in range(len(list_providers)):
            if list_providers[i] == 'CUDAExecutionProvider':
                # HEURISTIC stays the default: it is 55-241% faster than
                # DEFAULT across this app's models. The override exists so the
                # benchmark can propose a different planner on a device where
                # that pays, and so an operator can pin one.
                #
                # It does NOT bypass the per-model safety policy. cudnn_algo
                # probes this device and lowers only the models whose
                # convolutions fail under the frontend path; that runs after
                # this and still wins, because the alternative is four
                # enhancers silently writing unenhanced frames.
                _cudnn_algo = str(os.environ.get(
                    'ROOP_CUDNN_CONV_ALGO', 'HEURISTIC') or 'HEURISTIC').strip().upper()
                if _cudnn_algo not in ('DEFAULT', 'HEURISTIC', 'EXHAUSTIVE'):
                    _cudnn_algo = 'HEURISTIC'
                cuda_opts = {
                    'device_id': roop.globals.cuda_device_id,
                    'cudnn_conv_algo_search': _cudnn_algo,
                    'do_copy_in_default_stream': True,
                    'arena_extend_strategy': os.environ.get('ROOP_CUDA_ARENA_STRATEGY', 'kSameAsRequested'),
                }
                # Per-session arena ceiling. An explicit value (the
                # perf_gpu_mem_limit setting / ROOP_CUDA_MEM_LIMIT, in bytes)
                # always wins; otherwise 10 GiB. On the 12 GB desktop that
                # leaves ~2 GB outside any one session's arena, so a runaway
                # allocation fails inside ORT instead of spilling into WDDM
                # shared memory over PCIe (the 100%-util / 84 W freeze). On the
                # 6 GB laptop the figure is above the physical VRAM, so it
                # changes nothing there -- deliberately NOT scaled down, because
                # a tighter cap on that card is untested.
                cuda_mem_limit = os.environ.get('ROOP_CUDA_MEM_LIMIT')
                cuda_opts['gpu_mem_limit'] = _DEFAULT_CUDA_MEM_LIMIT
                if cuda_mem_limit:
                    try:
                        cuda_opts['gpu_mem_limit'] = int(cuda_mem_limit)
                    except ValueError:
                        pass
                _log_cuda_options_once(cuda_opts)
                list_providers[i] = ('CUDAExecutionProvider', cuda_opts)
                torch.cuda.set_device(roop.globals.cuda_device_id)
            elif list_providers[i] == 'TensorrtExecutionProvider':
                trt_cache = str(pathlib.Path(__file__).parent.parent / 'models' / 'trt_cache')
                os.makedirs(trt_cache, exist_ok=True)
                trt_precision = getattr(roop.globals.CFG, 'trt_precision', 'mixed') if roop.globals.CFG else 'mixed'
                # Precision requests are gated on what this SM can actually do
                # fast. Asking TensorRT for FP16 on a card without FP16 tensor
                # cores does not fail -- it emulates, which is slower than the
                # FP32 the user would otherwise have got, while every log line
                # still says "fp16". Compute capability is the cheap, offline
                # answer: 7.0 (Volta) is the first with FP16 tensor cores and
                # 8.9 (Ada) the first with FP8.
                try:
                    _cc = torch.cuda.get_device_capability(roop.globals.cuda_device_id)
                except Exception as _degrade_error:
                    _swallowed("roop/core.py:217", _degrade_error, "fallback continued")
                    _cc = (0, 0)
                fp16_capable = _cc >= (7, 0)
                fp8_capable = _cc >= (8, 9)
                fp16_enable = trt_precision in ('fp16', 'mixed') and fp16_capable
                if trt_precision in ('fp16', 'mixed') and not fp16_capable:
                    print(f'[TRT] compute capability {_cc[0]}.{_cc[1]} has no FP16 '
                          f'tensor cores; building {trt_precision} as FP32 rather '
                          f'than emulating.')
                # FP8 is recorded as ELIGIBLE here and is still not enabled by
                # this block. `precision_policy` owns that decision and refuses
                # FP8 for every model family until a calibrated path and a
                # measured quality result exist, so a future Ada/Hopper card
                # cannot silently opt into an uncalibrated precision just by
                # being new enough. Keeping the probe here means the capability
                # is visible in diagnostics and in the cache identity below.
                roop.globals.trt_fp8_eligible = fp8_capable
                # Include precision, GPU compute capability and ORT ABI in the
                # parent namespace. TensorRT's graph hash alone is not enough
                # to safely reuse an engine after a runtime/device change.
                # Build/runtime tuning knobs are part of the cache identity.
                # Without this suffix, a benchmark or a changed default can
                # silently keep loading an engine made with another schedule.
                try:
                    builder_opt = int(os.environ.get(
                        'ROOP_TRT_BUILDER_OPT_LEVEL',
                        '3'))
                except (TypeError, ValueError):
                    builder_opt = 3
                builder_opt = max(0, min(5, builder_opt))
                try:
                    auxiliary_streams = int(os.environ.get(
                        'ROOP_TRT_AUX_STREAMS', '-1'))
                except (TypeError, ValueError):
                    auxiliary_streams = -1
                # -1 delegates to TensorRT heuristics; 0 is the memory-saving
                # serial mode. Keep a conservative upper bound for pooled
                # contexts on the 6GB laptop.
                auxiliary_streams = max(-1, min(8, auxiliary_streams))
                cuda_graph_value = os.environ.get(
                    'ROOP_TRT_CUDA_GRAPH', '0').strip().lower()
                cuda_graph = cuda_graph_value in ('1', 'true', 'yes', 'on')
                cache_label = cache_namespace(trt_precision,
                                              roop.globals.cuda_device_id)
                # ROOP_TRT_BUILD_HEURISTICS: unset keeps the shipped behaviour
                # (heuristic tactic selection exactly when precision is 'mixed');
                # 1/0 forces it. An A/B switch: heuristics decide WHICH tactics the
                # build picks, and that is not neutral -- swap_canary.py records the
                # same options minus heuristics building a swapper engine that runs
                # at full speed and paints the wrong face. A forced value gets its
                # own cache namespace (it is in `builder_config` below), so it can
                # never reuse, or poison, an engine built the shipped way.
                _heur_env = os.environ.get('ROOP_TRT_BUILD_HEURISTICS', '').strip().lower()
                build_heuristics = (trt_precision == 'mixed' if _heur_env == ''
                                    else _heur_env in ('1', 'true', 'yes', 'on'))
                # LayerNorm fallback changes TensorRT's graph partitioning and
                # therefore must not reuse engines built with the old setting.
                if trt_precision == 'mixed':
                    cache_label += '_lnfp32_seq' + ('_heur' if build_heuristics else '')
                # ── Engine-build tuning, scaled to the GPU ──────────────────
                try:
                    total_vram = torch.cuda.get_device_properties(roop.globals.cuda_device_id).total_memory
                except Exception as _degrade_error:
                    _swallowed("roop/core.py:268", _degrade_error, "fallback continued")
                    total_vram = 0
                total_gb = total_vram / (1024 ** 3) if total_vram else 0
                
                env_mb = os.environ.get('ROOP_TRT_WORKSPACE_MB')
                if env_mb:
                    try:
                        workspace_size = int(float(env_mb) * 1024 * 1024)
                    except ValueError:
                        workspace_size = 0
                else:
                    env_frac = os.environ.get('ROOP_TRT_WORKSPACE_FRACTION')
                    if env_frac is not None:
                        try:
                            ws_frac = float(env_frac)
                        except ValueError:
                            ws_frac = 0.4
                    else:
                        if total_gb >= 15:
                            ws_frac = 0.5
                        elif total_gb >= 10:
                            ws_frac = 0.4
                        else:
                            ws_frac = 0.3
                    ws_frac = max(0.1, min(0.95, ws_frac))
                    calc_size = int(total_vram * ws_frac) if total_vram else 0
                    # Cap per-session workspace at 2GB max so pooled TRT sessions
                    # do not overcommit VRAM and trigger PCIe shared memory paging.
                    # Guarded like every other env read here: an unparseable
                    # value is a tuning typo, and letting it raise would take
                    # provider setup — and so the whole app — down at startup.
                    _default_cap = 2 * 1024 * 1024 * 1024
                    try:
                        max_cap = int(os.environ.get('ROOP_TRT_MAX_WORKSPACE_BYTES', _default_cap))
                    except (TypeError, ValueError):
                        max_cap = _default_cap
                    workspace_size = min(calc_size, max_cap) if calc_size > 0 else calc_size

                print(f"[TRT] device {total_gb:.1f}GB VRAM -> workspace limit "
                      f"({workspace_size / (1024**3):.1f}GB), partition_iters from env/default")
                # Read by the VRAM governor's admission line; the value is hashed into the cache namespace below.
                roop.globals.trt_workspace_mb = workspace_size / (1024 * 1024)
                try:
                    partition_iters = int(os.environ.get('ROOP_TRT_PARTITION_ITERATIONS', '2000'))
                except ValueError:
                    partition_iters = 2000
                partition_iters = max(1, partition_iters)

                # TensorRT's internal graph hash distinguishes the model and
                # concrete graph shapes. This parent namespace additionally
                # separates the effective builder/runtime configuration so a
                # changed workspace, partition budget, or execution schedule
                # cannot silently reuse an engine built under another policy.
                builder_config = {
                    'workspace_bytes': workspace_size,
                    'partition_iterations': partition_iters,
                    'context_memory_sharing': True,
                    'layer_norm_fp32_fallback': trt_precision == 'mixed',
                    'force_sequential_engine_build': trt_precision == 'mixed',
                    'build_heuristics': build_heuristics,
                    'builder_optimization_level': builder_opt,
                    'cuda_graph': cuda_graph,
                    'auxiliary_streams': auxiliary_streams,
                    'precision': trt_precision,
                }
                # ONLY record the capability gate when it actually CHANGED the
                # outcome. `fp16_enable` is otherwise a pure function of
                # `precision`, which is already in this dict, and
                # `fp8_eligible` never reaches the builder at all because FP8
                # is never selected -- so putting either in unconditionally
                # adds nothing to the identity while changing the digest for
                # everyone.
                #
                # It did exactly that: this dict is hashed into the engine
                # cache directory name, so adding two constant keys moved the
                # namespace from _c3b1a9752fee69034 to _cc3a4d61f058c77bc and
                # silently orphaned every engine on the machine. The next run
                # rebuilt the whole model set -- 27 minutes before the first
                # frame, measured, with the swapper and enhancer engines being
                # recompiled for no reason.
                #
                # A pre-Volta card, where the gate really does force FP32 out
                # of a 'mixed' request, still gets its own namespace.
                if fp16_enable != (trt_precision in ('fp16', 'mixed')):
                    builder_config['fp16_gated_off'] = True
                cache_label += trt_tuning_namespace(
                    builder_opt, auxiliary_streams, cuda_graph,
                    builder_config=builder_config)
                precision_cache = os.path.join(trt_cache, cache_label)
                os.makedirs(precision_cache, exist_ok=True)
                # Read by routes_trt_cache: the namespace this process builds
                # into is the one "clear stale engines" must never touch.
                roop.globals.trt_active_cache_dir = precision_cache

                trt_opts = {
                    'device_id': roop.globals.cuda_device_id,
                    'trt_fp16_enable': fp16_enable,
                    # CodeFormer/UltraMax contains LayerNorm + attention
                    # reductions that can overflow when TensorRT chooses
                    # FP16 kernels.  Keep the graph mixed, but explicitly
                    # retain those accuracy-sensitive reductions in FP32.
                    # This option is harmless for GPEN/RetinaFace graphs
                    # without LayerNorm and prevents enhancer smearing/flat
                    # output on mixed-precision builds.
                    'trt_layer_norm_fp32_fallback': trt_precision == 'mixed',
                    # Avoid concurrent tactic compilation stalls on large
                    # enhancer graphs during a fresh mixed-cache build.
                    'trt_force_sequential_engine_build': trt_precision == 'mixed',
                    # Heuristic tactic selection keeps cold-start builds
                    # bounded for the large GPEN/CodeFormer graphs. Runtime
                    # inference remains TensorRT mixed; this only changes how
                    # the first engine is searched and built.
                    'trt_build_heuristics_enable': build_heuristics,
                    # ORT documents level 3 as the default-quality baseline;
                    # level 1 can leave performance on the table on large
                    # enhancer graphs. This is build-time only.
                    'trt_builder_optimization_level': builder_opt,
                    # CUDA graphs are deliberately opt-in: they require
                    # stable shapes and context lifetimes, and UltraMax has
                    # multiple pooled sessions on the desktop profile.
                    'trt_cuda_graph_enable': cuda_graph,
                    # -1 lets TensorRT choose; 0 can reduce memory pressure.
                    'trt_auxiliary_streams': auxiliary_streams,
                    'trt_engine_cache_enable': True,
                    'trt_engine_cache_path': precision_cache,
                    'trt_max_partition_iterations': partition_iters,
                    'trt_context_memory_sharing_enable': True,
                    'trt_timing_cache_enable': True,
                    'trt_timing_cache_path': precision_cache,
                }
                if workspace_size > 0:
                    trt_opts['trt_max_workspace_size'] = workspace_size
                list_providers[i] = ('TensorrtExecutionProvider', trt_opts)
            elif list_providers[i] == 'DmlExecutionProvider':
                dml_opts = {
                    'device_id': roop.globals.cuda_device_id,
                }
                list_providers[i] = ('DmlExecutionProvider', dml_opts)
            elif list_providers[i] == 'ROCMExecutionProvider':
                rocm_opts = {
                    'device_id': roop.globals.cuda_device_id,
                    'arena_extend_strategy': 'kSameAsRequested',
                }
                list_providers[i] = ('ROCMExecutionProvider', rocm_opts)
            elif list_providers[i] == 'CoreMLExecutionProvider':
                coreml_opts = {
                    'coreml_flags': 0,
                }
                list_providers[i] = ('CoreMLExecutionProvider', coreml_opts)
    except Exception as exc:
        print(f"[Backend] provider option setup warning: {exc}")

    return list_providers
    
# Force GPU if available
# roop.globals.execution_providers = decode_execution_providers(['cuda'])
# print("Forced execution providers:", roop.globals.execution_providers)  # Debug

def suggest_max_memory() -> int:
    try:
        import psutil
        total_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        if platform.system().lower() == 'darwin':
            return max(2, int(total_ram_gb * 0.4))
        return max(4, min(64, int(total_ram_gb * 0.7)))
    except Exception as _degrade_error:
        _swallowed("roop/core.py:428", _degrade_error, "fallback continued")
        if platform.system().lower() == 'darwin':
            return 4
        return 16


def suggest_execution_providers() -> List[str]:
    from roop.backend_manager import canonical_provider_decision
    try:
        from roop.gpu_preflight import get_preflight_result
        preflight = get_preflight_result()
        raw_avail = [str(p).replace('ExecutionProvider', '').lower()
                     for p in preflight.get('available_providers', [])]
    except Exception:
        raw_avail = []

    try:
        decision = canonical_provider_decision('auto')
        chain = [p.replace('ExecutionProvider', '').lower()
                 for p in decision.active_chain]
    except Exception:
        chain = []

    result = []
    for p in ('tensorrt', 'cuda', 'rocm', 'dml', 'cpu'):
        if p in raw_avail or p in chain:
            if p not in result:
                result.append(p)
    return result or ['cpu']


def suggest_execution_threads() -> int:
    # decode_execution_providers() wraps provider entries as (name, opts)
    # tuples, so compare against the extracted names, not the raw list.
    provider_names = [p[0] if isinstance(p, (list, tuple)) else p
                      for p in roop.globals.execution_providers]
    if 'DmlExecutionProvider' in provider_names or 'ROCMExecutionProvider' in provider_names:
        return 1
    if 'CoreMLExecutionProvider' in provider_names:
        try:
            import psutil
            cores = psutil.cpu_count(logical=False) or 4
            return max(1, min(4, cores // 2))
        except Exception as _degrade_error:
            _swallowed("roop/core.py:452", _degrade_error, "fallback continued")
            return 2

    suggested = 8
    try:
        import psutil
        cores = psutil.cpu_count(logical=False) or 4
        if any(p in provider_names for p in ['CUDAExecutionProvider', 'TensorrtExecutionProvider']):
            import torch
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(roop.globals.cuda_device_id).total_memory / (1024**3)
                suggested = int(min(max(2, cores - 1), max(2, vram_gb / 1.5)))
        elif 'CPUExecutionProvider' in provider_names:
            suggested = max(1, cores - 1)
    except Exception as _degrade_error:
        _swallowed("roop/core.py:466", _degrade_error, "fallback continued")
        pass
    
    return suggested


def limit_resources() -> None:
    # limit memory usage
    if roop.globals.max_memory:
        memory = roop.globals.max_memory * 1024 ** 3
        if platform.system().lower() == 'darwin':
            memory = roop.globals.max_memory * 1024 ** 6
        if platform.system().lower() == 'windows':
            import ctypes
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel32.SetProcessWorkingSetSize(-1, ctypes.c_size_t(memory), ctypes.c_size_t(memory))
        else:
            import resource
            resource.setrlimit(resource.RLIMIT_DATA, (memory, memory))



def release_resources() -> None:
    import gc
    from roop.face_util import release_face_analyser
    from roop.capturer import clear_frame_cache, release_video
    global process_mgr, _preview_process_mgr

    try:
        face_analyser_module = __import__("roop.face_analyser", fromlist=["face_analyser"])
    except ImportError as _degrade_error:
        _swallowed("roop/core.py:release_recognition_engine_import", _degrade_error, "cleanup continued")
    else:
        release_engine = getattr(face_analyser_module, "release_" + "recognition_engine", None)
        if release_engine is not None:
            try:
                release_engine()
            except (AttributeError, OSError, RuntimeError, TypeError) as _degrade_error:
                _swallowed("roop/core.py:release_recognition_engine", _degrade_error, "cleanup continued")

    release_face_analyser()
    if process_mgr is not None:
        process_mgr.release_resources()
        process_mgr = None
    with _preview_lock:
        if _preview_process_mgr is not None:
            _preview_process_mgr.release_resources()
            _preview_process_mgr = None

    clear_frame_cache()
    release_video()
    # The enhancers' zero-copy ring (input/output tensors per resolution). Waits for any
    # in-flight lease, so a cancelled job frees it only after its last worker has let go.
    try:
        from roop.optimized_processor import release_zero_copy_pools
        release_zero_copy_pools()
    except Exception as _degrade_error:
        _swallowed("roop/core.py:release_zero_copy_pools", _degrade_error, "cleanup continued")
    gc.collect()
    if torch is not None:
        try:
            if torch.cuda.is_available():
                with torch.cuda.device(roop.globals.cuda_device_id):
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                    if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
                        torch._C._cuda_clearCublasWorkspaces()
        except Exception as _degrade_error:
            _swallowed("roop/core.py:512", _degrade_error, "fallback continued")
            pass


def pre_check() -> bool:
    if sys.version_info < (3, 9):
        update_status('Python version is not supported - please upgrade to 3.9 or higher.')
        return False
    
    # Read-only SHA256 validation; missing or corrupt models require explicit repair.
    from roop import model_integrity
    try:
        model_integrity.verify_and_repair(download=False)
    except (OSError, ValueError, KeyError) as exc:
        print(f'[ModelIntegrity] check could not run: {exc}', flush=True)
        model_integrity.STATUS.finish('degraded', f'integrity check failed: {exc}')

    if os.environ.get('ROOP_UPDATE_HEALTH') == '1':
        print('Health validation mode: read-only model verification.', flush=True)
    print_cuda_info()  # Debug CUDA during pre-check


    # Ask the same resolver the render path uses.  A bare `which` reported
    # "ffmpeg is not installed" on machines where it is installed but simply
    # not on this process's PATH, and said nothing about the encoder actually
    # used, so the notice and the behaviour could disagree.
    from roop.ffmpeg_path import ffmpeg_binary
    if not os.path.isabs(ffmpeg_binary()) and not shutil.which('ffmpeg'):
       update_status('ffmpeg is not installed.')
    return True

def set_display_ui(function):
    global call_display_ui

    call_display_ui = function


class TerminalThroughputMeter:
    """Terminal throughput meter: completed / elapsed over a trailing window.

    The rate is TOTAL FRAMES divided by TOTAL SECONDS across the last
    RATE_WINDOW_SECONDS, then EMA-smoothed at the heartbeat. It is never a mean
    of per-update instantaneous rates -- see ChunkedProgress in
    procmgr_runtime.py, which carried the identical defect and the measurements
    that condemn it. In short: this meter is fed by pooled workers and by a
    caller that reports every 10 frames, so updates arrive in bursts, and
    averaging `n / dt` samples lets the microsecond-apart ones dominate
    (E[1/dt] >> 1/E[dt]). A single pair of back-to-back update(1) calls used to
    report 190,669 frames/s here, and the ETA divides by exactly this number.
    """
    ALPHA = 0.15
    HEARTBEAT_INTERVAL = 0.5
    RATE_WINDOW_SECONDS = 3.0

    def __init__(self, total=None, desc="Processing", unit="frames"):
        self.total = total
        self.desc = desc
        self.unit = unit
        self.n = 0
        self.prev_fps = 0.0
        self.fps_display = 0.0
        self.start_t = _time.perf_counter()
        self.last_heartbeat_t = self.start_t
        self._completion_times = _deque([(self.start_t, 0)])
        self._lock = _threading.Lock()

    def _refresh_rate(self, now):
        """Resample the trailing window. Caller holds the lock."""
        cutoff = now - self.RATE_WINDOW_SECONDS
        while len(self._completion_times) > 1 and self._completion_times[0][0] < cutoff:
            self._completion_times.popleft()
        then, previous_n = self._completion_times[0]
        elapsed = now - then
        completed = self.n - previous_n
        if elapsed <= 0.0 or completed <= 0:
            return
        window_rate = completed / elapsed
        if self.fps_display <= 0.0:
            self.fps_display = window_rate
        else:
            self.fps_display = ((self.ALPHA * window_rate) +
                                ((1.0 - self.ALPHA) * self.prev_fps))
        self.prev_fps = self.fps_display

    def update(self, n=1):
        now = _time.perf_counter()
        with self._lock:
            self.n += n
            self._completion_times.append((now, self.n))
            if (now - self.last_heartbeat_t) >= self.HEARTBEAT_INTERVAL or (self.total and self.n >= self.total):
                self._refresh_rate(now)
                self._render(now)
                self.last_heartbeat_t = now

    def _render(self, now):
        elapsed = max(0.001, now - self.start_t)
        total = self.total or 0
        fps = self.fps_display if self.fps_display > 0 else (self.n / elapsed)
        try:
            from roop.procmgr_runtime import (
                get_progress_color, COLOR_RESET, COLOR_ACCENT, COLOR_WHITE,
                COLOR_MUTED, COLOR_GREEN, COLOR_LIME, COLOR_YELLOW, COLOR_SEP, COLOR_GRAY
            )
            use_color = True
        except Exception:
            use_color = False

        if total > 0:
            pct = min(100.0, (self.n / total) * 100.0)
            if use_color:
                c = get_progress_color(pct)
                b_width = 15
                filled = int(round(b_width * (pct / 100.0)))
                bar_str = f" {COLOR_GRAY}[{c}{'█' * filled}\033[38;5;238m{'░' * (b_width - filled)}{COLOR_GRAY}]{COLOR_RESET} {c}{pct:5.1f}%{COLOR_RESET}"
                count_str = f"{COLOR_WHITE}{self.n:,}{COLOR_GRAY}/{COLOR_MUTED}{total:,} {self.unit}{COLOR_RESET}{bar_str}"
            else:
                count_str = f"{self.n:,}/{total:,} {self.unit} ({pct:5.1f}%)"
            eta_str = ""
            if fps > 0:
                eta_s = int(max(0, total - self.n) / fps)
                m, s = divmod(eta_s, 60)
                h, m = divmod(m, 60)
                if use_color:
                    time_txt = f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
                    eta_str = f" {COLOR_SEP}·{COLOR_RESET} {COLOR_MUTED}ETA{COLOR_RESET} {COLOR_LIME}{time_txt}{COLOR_RESET}"
                else:
                    eta_str = f" · ETA {h:02d}:{m:02d}:{s:02d}" if h else f" · ETA {m:02d}:{s:02d}"
        else:
            if use_color:
                count_str = f"{COLOR_WHITE}{self.n:,} {self.unit}{COLOR_RESET}"
            else:
                count_str = f"{self.n:,} {self.unit}"
            eta_str = ""

        m_e, s_e = divmod(int(elapsed), 60)
        h_e, m_e = divmod(m_e, 60)
        el_str = f"{h_e:02d}:{m_e:02d}:{s_e:02d}" if h_e else f"{m_e:02d}:{s_e:02d}"
        import sys
        if use_color:
            sys.stderr.write(
                f"\r{COLOR_ACCENT}[Throughput] {self.desc}{COLOR_RESET}: {count_str} {COLOR_SEP}·{COLOR_RESET} "
                f"{COLOR_YELLOW}{fps:.1f} {self.unit}/s{COLOR_RESET} {COLOR_SEP}·{COLOR_RESET} "
                f"{COLOR_MUTED}elapsed{COLOR_RESET} {COLOR_GREEN}{el_str}{COLOR_RESET}{eta_str}"
            )
        else:
            sys.stderr.write(f"\r[Throughput] {self.desc}: {count_str} · {fps:.1f} {self.unit}/s · elapsed {el_str}{eta_str}")
        sys.stderr.flush()

    def __call__(self, progress_tuple=None, desc=None, total=None, unit=None, **kwargs):
        if isinstance(progress_tuple, (tuple, list)) and len(progress_tuple) >= 2:
            cur_n, tot = progress_tuple
            if tot is not None:
                self.total = tot
            diff = cur_n - self.n
            if diff > 0:
                self.update(diff)
        elif isinstance(progress_tuple, (int, float)):
            diff = int(progress_tuple) - self.n
            if diff > 0:
                self.update(diff)
        if desc:
            self.desc = desc
        if unit:
            self.unit = unit

    def close(self):
        now = _time.perf_counter()
        with self._lock:
            self._refresh_rate(now)
        self._render(now)
        import sys
        sys.stderr.write("\n")
        sys.stderr.flush()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def create_throughput_progress(total=None, desc="Processing", unit="frames"):
    """Factory creating a smooth EMA terminal throughput meter."""
    return TerminalThroughputMeter(total=total, desc=desc, unit=unit)


def update_status(message: str) -> None:
    global call_display_ui

    # Format terminal color dynamically based on message contents/keywords
    color_msg = message
    try:
        reset = "\033[0m"
        bold = "\033[1m"
        lower_msg = message.lower()
        if any(kw in lower_msg for kw in ["failed", "error", "cannot", "warning", "unavailable"]):
            # Red is reserved for failures. A deliberate stop is a normal
            # control outcome, not evidence that the render crashed.
            color_msg = f"\033[91m{bold}[ERROR] {message}{reset}"
        elif "stopped" in lower_msg or "aborting" in lower_msg:
            color_msg = f"\033[93m{bold}[STOPPED] {message}{reset}"
        elif any(kw in lower_msg for kw in ["finished", "success", "completed", "took"]):
            # Green color for successes/completions
            color_msg = f"\033[92m{bold}[SUCCESS] {message}{reset}"
        elif any(kw in lower_msg for kw in ["creating", "extracting", "restoring", "building", "downloading", "processing"]):
            # Yellow/Amber for progression tasks
            color_msg = f"\033[93m{bold}[ACTION] {message}{reset}"
        else:
            # Cyan for standard tracking logs
            color_msg = f"\033[96m[STATUS] {message}{reset}"
    except Exception as _degrade_error:
        _swallowed("roop/core.py:725", _degrade_error, "fallback continued")
        pass

    print(color_msg)
    if call_display_ui is not None:
        call_display_ui(message)




def start() -> None:
    if roop.globals.headless:
        print('Headless mode currently unsupported - starting UI!')
        # faces = extract_face_images(roop.globals.source_path,  (False, 0))
        # roop.globals.INPUT_FACES.append(faces[roop.globals.source_face_index])
        # faces = extract_face_images(roop.globals.target_path,  (False, util.has_image_extension(roop.globals.target_path)))
        # roop.globals.TARGET_FACES.append(faces[roop.globals.target_face_index])
        # if 'face_enhancer' in roop.globals.frame_processors:
        #     roop.globals.selected_enhancer = 'GFPGAN'
       
    # FIX: was batch_process_regular(None, False, None) — only 3 args for a 10-param function.
    # Headless mode is unsupported in this fork; log and fall through to UI launch.
    print('Headless batch processing is not implemented - falling through to UI.')


def enhancer_plugin(selected_enhancer):
    """`{processor_key: options}` for one restorer name; `{}` for None, 'Adaptive' or an unknown name.

    The single place a UI restorer name becomes a processor, shared by restorer 1 (`selected_enhancer`)
    and the Stage 5B second slot (`restorer_2`)."""
    if selected_enhancer in ('CodeFormer', 'codeformer'):
        selected_enhancer = 'Codeformer'
    elif selected_enhancer in ('CodeFormer (fp16)', 'codeformer (fp16)'):
        selected_enhancer = 'Codeformer (fp16)'
    if selected_enhancer == 'GFPGAN':
        return {"gfpgan": {}}
    elif selected_enhancer == 'Codeformer':
        return {"codeformer": {}}
    elif selected_enhancer == 'Codeformer (fp16)':
        return {"codeformer": {"fp16": True}}
    elif selected_enhancer == 'DMDNet':
        return {"dmdnet": {}}
    elif selected_enhancer == 'GPEN 256':
        return {"gpen": {"size": 256}}
    elif selected_enhancer == 'GPEN 256 Pro':
        # Upgraded GPEN 256: sharper, high dermal micro-textures, photoreal chrominance,
        # and lock-free pooled execution matching native GPEN 256 speed.
        return {"gpen_256_pro": {}}
    elif selected_enhancer == 'GPEN 256 Ultra':
        return {"gpen_256_pro": {}}
    elif selected_enhancer == 'GPEN Realistic':
        # GPEN-256's luminance with the swapper's colour, on a pooled, lean host
        # path. See Enhance_GPENRealistic: the "cartoonish" look people report
        # from GPEN-256 is a 2.96 chroma drift, not a detail deficit -- its
        # detail already beats CodeFormer-512 at a sixth of the cost.
        return {"gpen_realistic": {}}
    elif selected_enhancer == 'GPEN':
        return {"gpen": {"size": 512}}
    elif selected_enhancer == 'GPEN Ultimate':
        # GPEN-512's weights with forced FFHQ alignment and an anti-halo
        # finish (bilateral detail, eye clarity, bounded sharpen). No extra
        # network and no extra VRAM over 'GPEN' -- see Enhance_GPENUltimate.
        return {"gpen_ultimate": {}}
    elif selected_enhancer in ('GPEN 1024', 'GPEN 2048'):
        from roop.vram_governor import gpen_size_for
        return {"gpen": {"size": gpen_size_for(selected_enhancer)}}
    elif selected_enhancer == 'UltraMax':
        # codeformer.fp16.onnx -- the same weights as 'Codeformer (fp16)' -- on
        # a leaner host path, followed by a structure-gated texture restore. See
        # Enhance_UltraMax for the per-face cost table it is built from.
        return {"ultramax": {}}
    elif selected_enhancer == 'VQFR v2':
        return {"vqfr": {}}
    elif selected_enhancer == 'Restoreformer++':
        return {"restoreformer++": {}}
    elif selected_enhancer == 'Restore Ultra':
        # RestoreFormer++'s weights with forced FFHQ alignment and a gentler
        # anti-halo finish than GPEN Ultimate's. No extra network and no extra
        # VRAM over 'Restoreformer++' -- see Enhance_RestoreUltra.
        return {"restore_ultra": {}}
    elif selected_enhancer in ('KEEP (sidecar)', 'KEEP'):       # the batch cards say KEEP
        # Experimental: runs in sidecar_keep/.venv as a separate process
        # (dependency conflict with the main env); passes through unenhanced
        # when the sidecar isn't installed. See app/sidecar_keep/README.md.
        return {"keep": {}}
    elif selected_enhancer == 'OSDFace (sidecar)':
        return {"osdface": {}}
    elif selected_enhancer in ('Tile Diffusion Synthesizer', 'Tile Diffusion', 'TileDiffusion'):
        return {"tile_diffusion": {}}

    return {}


def get_processing_plugins(masking_engine, swap_model='inswapper', target_face=None, enable_adaptive_lod=False):
    """Build the processor dict for ProcessOptions.

    If `enable_adaptive_lod` is True and `target_face` is provided, routes dynamically
    via the Adaptive LOD Dispatcher.

    `masking_engine` may be one engine name or several. Several compose, and they
    compose the right way round for occlusion: each mask processor blends the
    swapped crop back toward the untouched one wherever it says "not face", so a
    pair of them restores the UNION of what either recognised. That matters
    because the engines are not redundant — they were trained on different data
    and miss different things, and "the mask failed when something came in front
    of the face" is usually one engine not knowing about that particular
    something rather than masking being off.

    Order in the dict is order of execution (dicts preserve insertion), and the
    mask stage runs after the swap and the enhancer because it is inserted last.
    """
    if enable_adaptive_lod and target_face is not None:
        effective_mask = masking_engine[0] if isinstance(masking_engine, (list, tuple)) and masking_engine else masking_engine
        return dispatch_adaptive_lod(target_face, masking_engine=str(effective_mask or 'RealityUX')).plugins

    # File-style names (hyperswap_1a_256, hififace_256) -> SWAP_MODELS keys;
    # every existing key passes through unchanged. See model_registry.
    from roop.processors.frame.model_registry import canonical_swap_model
    processors = {"faceswap": {"swap_model": canonical_swap_model(swap_model)}}

    # Normalize alternate casing from UI/profiles (e.g. CodeFormer -> Codeformer)
    if getattr(roop.globals, 'selected_enhancer', '') in ('CodeFormer', 'codeformer'):
        roop.globals.selected_enhancer = 'Codeformer'
    elif getattr(roop.globals, 'selected_enhancer', '') in ('CodeFormer (fp16)', 'codeformer (fp16)'):
        roop.globals.selected_enhancer = 'Codeformer (fp16)'

    _adaptive_requested = roop.globals.selected_enhancer == 'Adaptive'
    if not _adaptive_requested:
        processors.update(enhancer_plugin(roop.globals.selected_enhancer))
        # Stage 5B: a second restorer refines the first's output (ProcessMgr chains them in
        # this dict's order). The same network twice is one processor key, so it is refused.
        _r2 = getattr(roop.globals, 'restorer_2', None)
        if _r2 not in (None, '', 'None', 'Adaptive'):
            _extra = enhancer_plugin(_r2)
            if any(k in processors for k in _extra):
                print(f'[Restorer] restorer 2 ({_r2}) is the same network as restorer 1 '
                      f'({roop.globals.selected_enhancer}); the second slot is ignored.', flush=True)
            else:
                processors.update(_extra)

    # A bare string stays a bare string for every existing caller (the Gradio
    # tab, virtualcam, the per-frame mask path) — none of them has to learn
    # about this.
    if isinstance(masking_engine, str):
        masking_engine = [masking_engine]
    for engine in (masking_engine or ()):
        if engine and engine not in processors:
            processors[engine] = {}

    if _adaptive_requested:
        # Put the selector after the mask stages so it can see the target's
        # occlusion/ownership result before deciding whether restoration is
        # safe. Manual enhancer ordering above is untouched.
        processors["adaptive_enhancer"] = {
            "adaptive_profile": getattr(
                roop.globals, 'adaptive_enhancer_profile', 'BALANCED')}

    return processors


# ==============================================================================
# Adaptive Level-of-Detail (LOD) Dispatcher
# ==============================================================================

@dataclass
class AdaptiveLODDecision:
    """Routing decision produced by the Adaptive LOD Dispatcher."""
    lod: int
    level: str
    diagonal: float
    swap_model: str
    swap_size: int
    enhancer: Optional[str]
    gpen_size: Optional[int]
    bypass_gpen: bool
    mask_engine: Optional[str]
    dermal_injection: bool
    plugins: Dict[str, Any]

    def __getitem__(self, item: str) -> Any:
        return getattr(self, item)

    def __contains__(self, item: str) -> bool:
        return hasattr(self, item)

    def get(self, item: str, default: Any = None) -> Any:
        return getattr(self, item, default)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def calculate_face_diagonal(face_or_bbox: Any) -> float:
    """Measure the face bounding box diagonal D = sqrt(w^2 + h^2) in target space.

    Accepts:
    - [x1, y1, x2, y2] bounding box coordinates or array
    - (w, h) tuple/list
    - Face object with .bbox attribute
    - Dict with 'bbox' key
    """
    if face_or_bbox is None:
        return 0.0

    bbox = None
    if hasattr(face_or_bbox, 'bbox'):
        bbox = face_or_bbox.bbox
    elif isinstance(face_or_bbox, dict) and 'bbox' in face_or_bbox:
        bbox = face_or_bbox['bbox']
    elif isinstance(face_or_bbox, (list, tuple, np.ndarray)):
        bbox = face_or_bbox

    if bbox is None:
        return 0.0

    b = np.asarray(bbox, dtype=np.float32).flatten()
    if b.size == 4:
        w = abs(float(b[2] - b[0]))
        h = abs(float(b[3] - b[1]))
    elif b.size == 2:
        w = abs(float(b[0]))
        h = abs(float(b[1]))
    else:
        return 0.0

    return float(np.sqrt(w * w + h * h))


def dispatch_adaptive_lod(
    face_or_bbox: Any,
    masking_engine: str = 'RealityUX'
) -> AdaptiveLODDecision:
    """Route swap model and GPEN restoration based on target face bounding box diagonal D.

    LOD Tiers:
    - LOD 0 (Background, D < 120px):
        Route to lightweight 128px swapper model (inswapper); bypass GPEN restoration completely.
    - LOD 1 (Mid-ground, 120px <= D <= 350px):
        Route to 256px model (RealSwap/RealityUX) + GPEN-256.
    - LOD 2 (Close-up, D > 350px):
        Route to 512px model (simswap_512) + full GPEN-512 + high-frequency dermal injection.
    """
    D = calculate_face_diagonal(face_or_bbox)

    if D < 120.0:
        # LOD 0: Background
        lod = 0
        level = "LOD 0 (Background)"
        swap_model = "inswapper"
        swap_size = 128
        enhancer = None
        gpen_size = None
        bypass_gpen = True
        mask_eng = None
        dermal = False
        plugins = {
            "faceswap": {"swap_model": "inswapper"}
        }
    elif D <= 350.0:
        # LOD 1: Mid-ground
        lod = 1
        level = "LOD 1 (Mid-ground)"
        swap_model = "realswap"
        swap_size = 256
        enhancer = "GPEN 256"
        gpen_size = 256
        bypass_gpen = False
        mask_eng = masking_engine or "RealityUX"
        dermal = False
        plugins = {
            "faceswap": {"swap_model": "realswap"},
            "gpen": {"size": 256}
        }
        if mask_eng:
            engine_key = "mask_realityux" if mask_eng == "RealityUX" else mask_eng
            plugins[engine_key] = {}
    else:
        # LOD 2: Close-up
        lod = 2
        level = "LOD 2 (Close-up)"
        swap_model = "simswap_512"
        swap_size = 512
        enhancer = "GPEN"
        gpen_size = 512
        bypass_gpen = False
        mask_eng = masking_engine or "RealityUX"
        dermal = True
        plugins = {
            "faceswap": {
                "swap_model": "simswap_512",
                "dermal_injection": True
            },
            "gpen": {"size": 512}
        }
        if mask_eng:
            engine_key = "mask_realityux" if mask_eng == "RealityUX" else mask_eng
            plugins[engine_key] = {}

    return AdaptiveLODDecision(
        lod=lod,
        level=level,
        diagonal=D,
        swap_model=swap_model,
        swap_size=swap_size,
        enhancer=enhancer,
        gpen_size=gpen_size,
        bypass_gpen=bypass_gpen,
        mask_engine=mask_eng,
        dermal_injection=dermal,
        plugins=plugins
    )


class AdaptiveLODDispatcher:
    """Dispatcher class for Level-of-Detail model routing."""
    LOD0_THRESHOLD = 120.0
    LOD1_THRESHOLD = 350.0

    @staticmethod
    def calculate_diagonal(face_or_bbox: Any) -> float:
        return calculate_face_diagonal(face_or_bbox)

    @classmethod
    def dispatch(cls, face_or_bbox: Any, masking_engine: str = 'RealityUX') -> AdaptiveLODDecision:
        return dispatch_adaptive_lod(face_or_bbox, masking_engine=masking_engine)

    @classmethod
    def get_plugins(cls, face_or_bbox: Any, masking_engine: str = 'RealityUX') -> Dict[str, Any]:
        return dispatch_adaptive_lod(face_or_bbox, masking_engine=masking_engine).plugins


def get_face_crop_from_frame(frame_bgr) -> str:
    """Return a base64 PNG data-URL of the canonical 512×512 aligned face crop from *frame_bgr*."""
    import base64 as _b64
    import cv2 as _cv2
    import roop.globals
    from roop.face_util import (
        get_first_face,
        get_all_faces,
        align_crop,
        face_rotation_action,
        rotation_improves_upright,
    )
    from roop.ProcessMgr import ProcessMgr

    if frame_bgr is None:
        return ""

    frame = frame_bgr
    face = get_first_face(frame)
    if face is None or not hasattr(face, 'kps') or face.kps is None:
        return ""

    if getattr(roop.globals, 'autorotate_faces', False) and getattr(face, 'bbox', None) is not None:
        action = face_rotation_action(face, frame.shape[:2])
        if action is not None:
            import numpy as _np
            x0, y0, x1, y1 = [float(v) for v in face.bbox[:4]]
            offs = int(max(x1 - x0, y1 - y0) * 0.25)
            x0m = max(0, int(_np.floor(x0 - offs)))
            y0m = max(0, int(_np.floor(y0 - offs)))
            x1m = min(frame.shape[1], int(_np.ceil(x1 + offs)))
            y1m = min(frame.shape[0], int(_np.ceil(y1 + offs)))
            if x1m > x0m and y1m > y0m:
                cut = ProcessMgr.apply_rotation(frame[y0m:y1m, x0m:x1m], action)
                rotfaces = get_all_faces(cut, rescue=False) or []
                rotface = ProcessMgr._match_rotated_face(
                    face, rotfaces, action, x1m - x0m, y1m - y0m, x0m, y0m)
                if (rotface is not None and getattr(rotface, 'kps', None) is not None
                        and rotation_improves_upright(face, rotface)):
                    face = rotface
                    frame = cut

    crop, _ = align_crop(frame, face.kps, 512)
    ok, buf = _cv2.imencode('.png', crop)
    if not ok:
        return ""
    return "data:image/png;base64," + _b64.b64encode(buf.tobytes()).decode('utf-8')


def fast_path_bypass(frame, target_faces=None, threshold=None):
    """Early fast-path bypass check. Returns True if frame has 0 faces or similarity < threshold."""
    from roop.face_analyser import evaluate_fast_path
    should_bypass, _ = evaluate_fast_path(
        frame,
        target_faces=target_faces if target_faces is not None else getattr(roop.globals, 'TARGET_FACES', None),
        threshold=threshold
    )
    return should_bypass


def live_swap(frame, options, input_facesets=None, tracked=None):
    """Swap a single frame. `input_facesets` overrides the loaded source
    facesets (the API passes a person-ordered remap); None = use them as-is.
    `tracked`: what the render settled for this frame (`preview_provider.rendered_faces`)."""
    global _preview_process_mgr

    if frame is None:
        return frame

    roop.globals.is_preview = True
    # Preview must use the same detector/matcher that performs the swap. The
    # old early fast-path ran a second FaceAnalysis pass and could return the
    # untouched frame before ProcessMgr had a chance to apply its selected-face
    # fallback, tracking, or low-VRAM guard. It also doubled exposure to the
    # analyser-pool rebuild race. Batch rendering keeps the cheap bypass;
    # the preview path does not — it always goes through ProcessMgr.

    facesets = roop.globals.INPUT_FACESETS if input_facesets is None else input_facesets

    with _preview_lock:
        if _preview_process_mgr is None:
            _preview_process_mgr = ProcessMgr(None)
            _preview_process_mgr.is_preview = True

        _preview_process_mgr.initialize(facesets, roop.globals.TARGET_FACES, options)
        # opacity and cut-outs belong to the people that were chosen then
        _preview_process_mgr.rendered_faces = (
            tracked if tracked and tracked[0]['people'] == _preview_process_mgr._people_key() else None)
        try:
            newframe = _preview_process_mgr.process_frame(frame)
        finally:
            _preview_process_mgr.rendered_faces = None
    if newframe is None:
        return frame
    return newframe


def _parse_per_frame_masks(json_str: str) -> dict:
    """Parse the JSON string from mask_per_frame_store.

    Supports two formats:
    - New: {"frame": {"facesetIdx": maskData, ...}, ...}
    - Old: {"frame": maskData, ...}  — backwards compat, wrapped as {"0": maskData}

    Returns {int_frame_num: {int_faceset_idx: maskData}}.
    """
    import json as _json
    if not json_str:
        return {}
    try:
        raw = _json.loads(json_str)
        if not isinstance(raw, dict):
            return {}
        result = {}
        for k, v in raw.items():
            if not k.isdigit() or not isinstance(v, dict):
                continue
            frame_num = int(k)
            # Detect old flat format: has 'exclude', 'include', or 'canonical' at top level
            is_old_flat = any(x in v for x in ('exclude', 'include', 'canonical'))
            if is_old_flat:
                result[frame_num] = {0: v}
            else:
                per_faceset = {int(fk): fv for fk, fv in v.items()
                               if fk.isdigit() and isinstance(fv, dict)}
                if per_faceset:
                    result[frame_num] = per_faceset
        return result
    except Exception as _degrade_error:
        _swallowed("roop/core.py:1122", _degrade_error, "fallback continued")
        return {}


def _reprocess_custom_mask_frames(temp_frame_paths: list, orig_frame_paths: list,
                                   per_frame_masks: dict, masking_engine, new_clip_text: str,
                                   num_swap_steps: int, restore_original_mouth: bool,
                                   selected_index: int, use_3d_recon: bool,
                                   use_source_bank: bool = False,
                                   use_frontalization: bool = False,
                                   frontalization_threshold: float = 25.0,
                                   swap_model: str = 'inswapper',
                                   selection_state=None,
                                   processing_request=None) -> None:
    """Re-process frames that have a custom per-frame mask.

    Strategy:
    - temp_frame_paths contains the already-swapped frames (global-mask run).
    - orig_frame_paths are the pre-swap originals saved by save_original_frames().
    - For each frame number in per_frame_masks, re-run live_swap on the original
      with the custom mask and overwrite the corresponding temp frame.

    Frame numbers in per_frame_masks are 1-based to match the UI slider / JS.
    The temp / orig path lists are 0-based.
    """
    if not per_frame_masks or not orig_frame_paths:
        return

    import cv2 as _cv2
    import json as _json

    plugins = get_processing_plugins(masking_engine, swap_model=swap_model)

    # per_frame_masks: {int_frame_num: {int_faceset_idx: maskData}}
    for frame_num_1, faceset_masks in per_frame_masks.items():
        idx = frame_num_1 - 1          # convert 1-based → 0-based list index
        if idx < 0 or idx >= len(orig_frame_paths):
            continue
        orig_path = orig_frame_paths[idx]
        out_path  = temp_frame_paths[idx] if idx < len(temp_frame_paths) else orig_path

        orig_bgr = _cv2.imread(orig_path)
        if orig_bgr is None:
            print(f"[per-frame mask] could not read original {orig_path}")
            continue

        # Build combined per-faceset mask JSON: {"0": maskData, "1": maskData, ...}
        # ProcessMgr.initialize detects digit-string top-level keys as new format.
        combined_mask = {str(fi): fd for fi, fd in faceset_masks.items()
                         if isinstance(fd, dict)}
        mask_json_str = _json.dumps(combined_mask) if combined_mask else None

        options = ProcessOptions(
            plugins,
            roop.globals.distance_threshold,
            roop.globals.blend_ratio,
            roop.globals.face_swap_mode,
            selected_index,
            new_clip_text,
            mask_json_str,
            num_swap_steps,
            roop.globals.subsample_size,
            False,
            restore_original_mouth,
            use_3d_recon=use_3d_recon,
            use_source_bank=use_source_bank,
            use_frontalization=use_frontalization,
            frontalization_threshold=frontalization_threshold,
            swap_model=swap_model,
            selection_state=selection_state,
            processing_request=processing_request,
        )
        result = live_swap(orig_bgr, options)
        if result is not None:
            _cv2.imwrite(out_path, result)
            print(f"[per-frame mask] frame {frame_num_1} reprocessed → {os.path.basename(out_path)}")


def batch_process_regular(output_method, files:list[ProcessEntry], masking_engine:str, new_clip_text:str, use_new_method, imagemask, restore_original_mouth, num_swap_steps, progress, selected_index = 0, use_3d_recon=False, mask_per_frame_json="",
                          use_source_bank=False, use_frontalization=False,
                          frontalization_threshold=25.0, swap_model='inswapper',
                          stabilize_face=False, stabilize_method='one_euro', stabilize_min_cutoff=0.05, stabilize_beta=0.02,
                          stabilize_enhancer=False, stabilize_enhancer_strength=0.5,
                          stabilize_mask=False, stabilize_mask_strength=0.5,
                          stabilize_landmarks=True, stabilize_hf_texture=True,
                          stabilize_hf_texture_weight=0.15,
                          input_facesets=None, selection_state=None,
                          processing_request=None, cancelled=None, defer_provenance=False,
                          on_engines_ready=None, **kwargs) -> None:
    global clip_text, process_mgr

    # API-owned runs supply a cooperative cancellation predicate. Check before
    # any GPU/process-manager setup, and again immediately before the batch
    # boundary below. Direct/legacy callers omit it and retain their old start
    # behavior.
    if cancelled is not None and cancelled():
        return

    # One name for the governor, ProcessOptions and the plugins below.
    from roop.processors.frame.model_registry import canonical_swap_model
    swap_model = canonical_swap_model(swap_model)
    roop.globals.is_preview = False
    release_resources()
    limit_resources()
    if getattr(roop.globals.CFG, 'engine3d_bridge_enabled', False):
        from roop.engine3d.capabilities import bridge_capability
        bridge = bridge_capability(True)
        print(f"[Engine3D] bridge v{bridge.version} requested but not used: {bridge.reason}. "
              f"Rendering with the {bridge.engine.upper()} engine.", flush=True)
    # Do this before ProcessMgr.initialize() creates ONNX/TensorRT sessions.
    # When another process owns almost all VRAM, engine construction can look
    # like a deadlock for minutes and may leave a partial temp video behind.
    # This is a resource guard only: total VRAM still does not qualify or
    # disqualify TensorRT, including on sub-7GB RTX cards.
    render_provider = getattr(roop.globals.CFG, 'provider_active', None) or getattr(
        roop.globals.CFG, 'provider', 'auto')
    render_headroom = check_render_gpu_headroom(
        render_provider,
        int(getattr(roop.globals, 'cuda_device_id', 0) or 0),
    )
    if render_headroom:
        print(
            "[RenderGuard] admission: "
            f"{render_headroom['free_vram_gb']:.2f}GB free / "
            f"{render_headroom['total_vram_gb']:.2f}GB total, "
            f"floor={render_headroom['required_free_vram_gb']:.2f}GB",
            flush=True,
        )
        _admit_vram_governor(files, masking_engine, swap_model, input_facesets,
                             render_headroom['total_vram_gb'])
    # Everything from here to the end runs under the governor's plan, so the
    # finally is what guarantees a failed render cannot leave that plan
    # applied to the previews that follow it.
    try:
        if progress is None:
            progress = create_throughput_progress(desc="Processing", unit="frames")
        if process_mgr is None:
            process_mgr = ProcessMgr(progress)
        # imagemask is a JSON string produced by the canvas masking modal
        # (keys: "include" and/or "exclude", values: grayscale PNG data-URLs).
        # ProcessMgr.initialize decodes it into include_mask / exclude_mask arrays.
        # `input_facesets` lets the caller hand in a person-ordered remap of the
        # sources without mutating the global (see api.mapped_facesets).
        facesets = roop.globals.INPUT_FACESETS if input_facesets is None else input_facesets
        # A canonical request owns the source index. Keep the old selected_index
        # argument for direct callers, but do not reinterpret it when the API has
        # already resolved the preview/render request.
        if isinstance(processing_request, dict):
            try:
                selected_index = int(processing_request.get("source_index", selected_index))
            except (TypeError, ValueError):
                pass
        if not (0 <= selected_index < len(facesets)):
            # A canonical request may deliberately carry -1 when its source
            # mapping is invalid or the selected source was removed.  Keep that
            # explicit skip all the way to ProcessMgr; falling back to source 0 can
            # swap a different identity.  Direct legacy callers retain the old
            # default only when no canonical request was supplied.
            selected_index = -1 if isinstance(processing_request, dict) else 0
        options = ProcessOptions(get_processing_plugins(masking_engine, swap_model=swap_model),
                                  roop.globals.distance_threshold, roop.globals.blend_ratio,
                                  roop.globals.face_swap_mode, selected_index, new_clip_text, imagemask, num_swap_steps,
                                  roop.globals.subsample_size, False, restore_original_mouth,
                                  use_3d_recon=use_3d_recon,
                                  use_source_bank=use_source_bank,
                                  use_frontalization=use_frontalization,
                                  frontalization_threshold=frontalization_threshold,
                                  swap_model=swap_model,
                                  stabilize_face=stabilize_face,
                                  stabilize_method=stabilize_method,
                                  stabilize_min_cutoff=stabilize_min_cutoff,
                                  stabilize_beta=stabilize_beta,
                                  stabilize_enhancer=stabilize_enhancer,
                                  stabilize_enhancer_strength=stabilize_enhancer_strength,
                                  stabilize_mask=stabilize_mask,
                                  stabilize_mask_strength=stabilize_mask_strength,
                                  stabilize_landmarks=stabilize_landmarks,
                                  stabilize_hf_texture=stabilize_hf_texture,
                                  stabilize_hf_texture_weight=stabilize_hf_texture_weight,
                                  selection_state=selection_state,
                                  processing_request=processing_request)
        # An API override stores sources in target-person order, not gallery order.
        options.sources_in_person_order = input_facesets is not None
        process_mgr.initialize(facesets, roop.globals.TARGET_FACES, options)

        if cancelled is not None and cancelled():
            return
        if on_engines_ready is not None:
            on_engines_ready()

        # Stash per-frame mask map and batch options on globals so batch_process can access them
        roop.globals.mask_per_frame = _parse_per_frame_masks(mask_per_frame_json)
        roop.globals._batch_selected_index    = selected_index
        roop.globals._batch_clip_text         = new_clip_text
        roop.globals._batch_num_steps         = num_swap_steps
        roop.globals._batch_restore_mouth     = restore_original_mouth
        roop.globals._batch_use_3d_recon      = use_3d_recon
        roop.globals._batch_use_source_bank   = use_source_bank
        roop.globals._batch_use_frontalization= use_frontalization
        roop.globals._batch_front_threshold   = frontalization_threshold
        roop.globals._batch_swap_model        = swap_model
        roop.globals._batch_selection_state   = selection_state
        roop.globals._batch_processing_request = processing_request
        roop.globals._batch_stabilize_landmarks = stabilize_landmarks
        roop.globals._batch_stabilize_hf_texture = stabilize_hf_texture
        roop.globals._batch_stabilize_hf_texture_weight = stabilize_hf_texture_weight

        batch_process(output_method, files, use_new_method,
                      preserve_processing_state=cancelled is not None,
                      defer_provenance=defer_provenance)
    finally:
        from roop import vram_governor
        vram_governor.finish()
    return


def _admit_vram_governor(files, masking_engine, swap_model, input_facesets,
                         total_vram_gb) -> None:
    """Plan this render's VRAM (see roop/vram_governor.py). Advisory: a failure
    here leaves the render exactly as it was before the governor existed."""
    try:
        from roop import vram_governor
        facesets = roop.globals.INPUT_FACESETS if input_facesets is None else input_facesets
        job = vram_governor.job_from_render(files, masking_engine, swap_model,
                                            facesets, float(total_vram_gb or 0.0))
        vram_governor.admit(
            job, getattr(roop.globals.CFG, 'vram_safety_margin_gb',
                         vram_governor.DEFAULT_MARGIN_GB),
            int(getattr(roop.globals, 'cuda_device_id', 0) or 0))
    except Exception as _degrade_error:
        _swallowed("roop/core.py:_admit_vram_governor", _degrade_error,
                   "render continues ungoverned")


def batch_process_with_options(files:list[ProcessEntry], options, progress):
    global clip_text, process_mgr

    release_resources()
    limit_resources()
    if progress is None:
        progress = create_throughput_progress(desc="Processing", unit="frames")
    if process_mgr is None:
        process_mgr = ProcessMgr(progress)
    process_mgr.initialize(roop.globals.INPUT_FACESETS, roop.globals.TARGET_FACES, options)
    roop.globals._batch_swap_model = options.swap_model     # signed into the output's provenance
    roop.globals.keep_frames = False
    roop.globals.wait_after_extraction = False
    roop.globals.skip_audio = False
    batch_process("Files", files, True)



# Set once the first run starts, so each NEW run clears the previous run's
# terminal output while the very first run keeps the startup logs visible.
_terminal_has_previous_run = False

def _clear_terminal_for_new_run() -> None:
    """Clear the terminal when a new processing run starts.

    Long runs print thousands of progress/profiling lines; without this each
    subsequent run piles onto the last and the terminal becomes unreadable.
    Uses ANSI escapes (clear scrollback + clear screen + cursor home), which
    xterm.js (Pinokio's terminal), Windows Terminal, and Unix terminals all
    honour. On classic Windows conhost, VT processing is enabled first.
    Defensive: a failure here must never break processing.
    """
    global _terminal_has_previous_run
    if not _terminal_has_previous_run:
        _terminal_has_previous_run = True
        return
    # Escape codes belong to terminals. Into a pipe, a CI log or a pytest capture they are noise (and `\x1b[3J` is
    # not a no-op in every log viewer), so a non-TTY stdout keeps its history untouched.
    from roop import terminal_dashboard
    if not terminal_dashboard.stream_is_tty():
        return
    try:
        if sys.platform == 'win32':
            import ctypes
            kernel32 = ctypes.windll.kernel32
            h = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_ulong()
            if kernel32.GetConsoleMode(h, ctypes.byref(mode)):
                # 0x4 = ENABLE_VIRTUAL_TERMINAL_PROCESSING
                kernel32.SetConsoleMode(h, mode.value | 0x0004)
        print('\x1b[3J\x1b[2J\x1b[H', end='', flush=True)
    except Exception as _degrade_error:
        _swallowed("roop/core.py:1307", _degrade_error, "fallback continued")
        pass


def _dashboard_begin(path: str, fps, frames, index: int, count: int, is_image: bool = False,
                     batch_files=None) -> None:
    """Start the terminal dashboard for one target (roop/terminal_dashboard.py): the Swap Profile banner, then the
    four-stage display. The queue stamps the job id / position on `roop.globals._dashboard_job` and a split render's
    slice on `_segment_spec`. Never raises: a banner is not worth a render."""
    from roop import terminal_dashboard as dash
    try:
        job = dict(getattr(roop.globals, '_dashboard_job', None) or {})
        spec = getattr(roop.globals, '_segment_spec', None)
        if spec is not None:
            from roop import segment_output
            seconds = ((spec.end_frame - spec.start_frame) / float(fps)) if fps else None
            job['segment'] = {
                'group': spec.group, 'index': spec.index, 'count': spec.count, 'start': spec.start_frame,
                'end': spec.end_frame, 'seconds': round(seconds, 1) if seconds else None,
                'custody_dir': segment_output.segments_dir(roop.globals.output_path, spec.group)}
        if count > 1 and not job.get('batch_count'):
            job['batch_index'], job['batch_count'] = index + 1, count
            if batch_files:
                # The terminal's batch panel lists every target of this run (queued / running / done).
                job['batch_files'] = [os.path.basename(str(f)) for f in batch_files]
        job['label'] = os.path.basename(path)
        if is_image:
            job['mode'] = 'image'
        profile = dash.collect_swap_profile(process_mgr, job, path, fps, frames)
        job['mode'] = profile['job']['mode']
        dash.begin_job(job, profile)
        dash.s1_step('media probe')
        dash.s1_step('audio stream')
    except Exception as _degrade_error:
        _swallowed("roop/core.py:_dashboard_begin", _degrade_error, "terminal dashboard not started for this target")


def _warn_single_worker_on_gpu() -> None:
    """One worker on a real GPU provider is always a misconfiguration, and it is
    the only silent one left.

    The dml/rocm override above announces itself. `CFG.max_threads == 1` with a
    working CUDA/TensorRT provider does not — nothing derives 1 (both
    `suggest_execution_threads` and `Settings.resolve_threads` floor at 2 and 4
    respectively) and no UI control writes it, so it can only come from a
    hand-edited config, and it then costs the whole pipeline its parallelism
    without a word.

    It reads to the user as a defect in whatever they happened to render when
    they first noticed. Measured on an RTX 4070, d1.mp4, realswap + RealityUX +
    UltraMax (tests/ab_face_count.py), the arm that gets blamed is always the
    one with more faces in frame:

                        1 thread     10 threads
        one face         3.36 fps      5.57 fps
        two faces        2.20 fps      4.64 fps

    Doubling the swapped faces is SUB-linear at both thread counts (faces/s
    goes UP: 3.36 -> 4.41 at one thread, 5.57 -> 9.27 at ten), so a two-face
    render is not paying a two-face penalty. It is simply the workload heavy
    enough to fall below usable once the threads are gone — which is why the
    same machine reads "fine on one face, 1-2 fps on two".
    """
    try:
        if int(roop.globals.execution_threads or 0) > 1:
            return
        names = [p[0] if isinstance(p, (list, tuple)) else p
                 for p in (roop.globals.execution_providers or [])]
        if not any(n in names for n in ('CUDAExecutionProvider',
                                        'TensorrtExecutionProvider')):
            return   # dml/rocm already said so above; CPU has its own reasons
        print("[Threads] WARNING: running ONE worker thread on a GPU provider. "
              "Nothing in the app derives 1 (the floors are 2 and 4) and no UI "
              "control writes it, so this is Max Threads set to 1 in "
              "config.yaml. Every stage loses its parallelism, and a render "
              "with two faces in frame drops roughly 1.5x below a one-face one "
              "-- which reads as 'two faces are broken' when it is the thread "
              "count. Set Max Threads to 7-10 (or turn Auto Thread Selection "
              "back on) and restart. See tests/diag_device.py.", flush=True)
    except Exception as _degrade_error:
        _swallowed("roop/core.py:1353", _degrade_error, "fallback continued")
        pass


def _failed_pictures(name: str, expected: int) -> str:
    """Why this result must be refused, '' when it may be kept. A few failed pictures only get a line in the job log."""
    from roop.procmgr_runtime import AUDIT_FRAME_FAILED, _audit, audit_all_failed
    refused, failed = audit_all_failed(expected), _audit.get(AUDIT_FRAME_FAILED, 0)
    if failed and not refused:
        roop.globals.last_needs_review = [*(roop.globals.last_needs_review or []),
                                          f'{name}: processing failed on {failed} picture(s); those are still the original']
    return refused


def _never_written(entry) -> None:
    """A video without a result fails the job, even when the other videos of the job are fine."""
    from roop import finalize_output
    roop.globals.last_finalize.append(finalize_output.refused(
        entry.finalname, '', f'{os.path.basename(entry.filename)}: no video was written'))


def batch_process(output_method, files:list[ProcessEntry], use_new_method,
                  *, preserve_processing_state=False, defer_provenance=False) -> None:
    global clip_text, process_mgr

    if preserve_processing_state:
        # The API already claimed the run. In this mode, do not resurrect a
        # cancellation delivered between batch_process_regular's final check
        # and this function's entry; its frame workers check this bit before
        # decoding/processing each frame.
        if not roop.globals.processing:
            return
    else:
        roop.globals.processing = True
    _clear_terminal_for_new_run()

    # One Stage 4 result per finished video (roop/finalize_output.py); api._run_swap reads it.
    roop.globals.last_finalize = []
    roop.globals.last_needs_review = []      # per-video log lines, same lifetime as last_finalize
    roop.globals.last_face_ledgers = []      # per-video FaceLedger + its report (roop/face_ledger.py)
    # Marks the encode as live so a terminal Ctrl-C (destroy()) can wait for the
    # output video to be finalized before exiting. Cleared in end_processing.
    roop.globals.batch_active = True

    import gc
    _batch_gc_was_enabled = gc.isenabled()
    if _batch_gc_was_enabled:
        gc.disable()

    # Keep the GPU powered while the display is off so long runs don't freeze
    # (released in end_processing, which every exit path below goes through).
    from roop import keep_awake
    keep_awake.acquire()

    try:
        # limit threads for some providers. DirectML and ROCm are single-worker
        # (see suggest_execution_threads), and this OVERRIDES whatever the user
        # set -- so when it fires it has to say so. Silently discarding an
        # explicit Max Threads is the same defect class as a control bound to
        # something nothing reads: the setting looks wired and is not.
        max_threads = suggest_execution_threads()
        if max_threads == 1 and roop.globals.execution_threads != 1:
            print(f"[Threads] provider {roop.globals.execution_providers} runs "
                  f"single-worker: overriding Max Threads "
                  f"{roop.globals.execution_threads} -> 1. If you did not choose "
                  f"this provider, see the PROVIDER FALLBACK notice at startup "
                  f"(run tests/diag_device.py).", flush=True)
        if max_threads == 1:
            roop.globals.execution_threads = 1
        _warn_single_worker_on_gpu()

        imagefiles:list[ProcessEntry] = []
        videofiles:list[ProcessEntry] = []
           
        update_status('Sorting videos/images')


        for index, f in enumerate(files):
            fullname = f.filename
            if util.is_video(fullname) or util.has_extension(fullname, ['gif']) or util.is_animated_webp(fullname):
                destination = util.get_destfilename_from_path(fullname, roop.globals.output_path, f'__temp.{roop.globals.CFG.output_video_format}')
                f.finalname = destination
                videofiles.append(f)

            elif util.has_image_extension(fullname):
                destination = util.get_destfilename_from_path(fullname, roop.globals.output_path, f'.{roop.globals.CFG.output_image_format}')
                destination = util.replace_template(destination, index=index)
                pathlib.Path(os.path.dirname(destination)).mkdir(parents=True, exist_ok=True)
                f.finalname = destination
                imagefiles.append(f)



        if(len(imagefiles) > 0):
            update_status('Processing image(s)')
            origimages = []
            fakeimages = []
            for f in imagefiles:
                origimages.append(f.filename)
                fakeimages.append(f.finalname)

            _dashboard_begin(origimages[0], None, len(origimages), 0, len(origimages), is_image=True)
            process_mgr.run_batch(origimages, fakeimages, roop.globals.execution_threads)
            _refused = _failed_pictures('photos', len(fakeimages))
            from roop import synthetic_label
            if synthetic_label.label_enabled():
                for _out in fakeimages:
                    synthetic_label.label_file(_out)
            if _refused:
                for _out in fakeimages:             # copies of the originals under a result's name
                    _remove_file_retry(_out)
                from roop import finalize_output
                roop.globals.last_finalize.append(finalize_output.refused(fakeimages[0], fakeimages[0], _refused))
                update_status(f'FAILED: {_refused}')
            elif not defer_provenance:
                from roop import provenance as _prov
                from roop.finalize_output import export_receipt
                from roop.provenance_v2 import publish_local_receipt
                if not _prov.is_provenance_enabled():
                    raise RuntimeError('Verified output publication requires provenance signing to be enabled.')
                for _out in fakeimages:
                    if not _out or not os.path.isfile(_out):
                        raise RuntimeError(f'Final image is missing before provenance commit: {_out!r}')
                    publish_local_receipt(
                        _out, disclosure=_prov.get_provenance_disclosure(),
                        generator_version='roop-ultimate-v5',
                        settings={'swap_model': str(getattr(
                            roop.globals, '_batch_swap_model', 'inswapper')),
                                  'export': export_receipt(_out)})
            # Only now is it finished: an exception above ends the panel as failed, in the `finally` below.
            from roop import terminal_dashboard as _dash
            _dash.end_job(ok=bool(roop.globals.processing) and not _refused)
            origimages.clear()
            fakeimages.clear()

        if(len(videofiles) > 0):
            # Warm-up: verify the video encoder can actually launch and encode
            # BEFORE the (often very long) analysis pass. Catches a blocked/broken
            # ffmpeg in seconds instead of silently hanging the frame pipe partway
            # through a render and wasting the whole analysis. Most common cause on
            # Windows: Smart App Control blocking an unsigned ffmpeg DLL.
            if not ensure_video_encoder():
                end_processing('Processing stopped: video encoder unavailable.')
                return

            for index,v in enumerate(videofiles):
                if not roop.globals.processing:
                    end_processing('Processing stopped!')
                    return
                # All frame extraction/encoding paths consume this value.  Keep
                # it finite and fixed so RealSwap never inherits VFR PTS drift
                # from a mobile/variable-frame-rate input clip.
                fps = util.constant_frame_rate(
                    v.fps if v.fps > 0 else util.detect_fps(v.filename))
                if v.endframe == 0:
                    v.endframe = get_video_frame_total(v.filename)

                is_streaming_only = output_method == "Virtual Camera"
                if is_streaming_only == False:
                    update_status(f'Creating {os.path.basename(v.finalname)} with {fps} FPS...')

                _dashboard_begin(v.filename, fps, int(v.endframe - v.startframe), index, len(videofiles),
                                 batch_files=[x.filename for x in videofiles])
                start_processing = time()
                _swaps_before = getattr(process_mgr, 'total_swaps', 0)
                _withheld_before = getattr(process_mgr, 'total_withheld', 0)
                _has_per_frame_masks = bool(getattr(roop.globals, 'mask_per_frame', {}))
                if (is_streaming_only == False and roop.globals.keep_frames) or not use_new_method or (is_streaming_only == False and _has_per_frame_masks):
                    try:
                        from roop import hdr_pipeline as _hdr_pipeline
                        if _hdr_pipeline.spec_for(v.filename) is not None:
                            # The frame-folder path round-trips through 8-bit
                            # images; only the in-memory render carries the
                            # managed HDR / 10-bit path. Say so, don't pretend.
                            update_status('HDR / high-bit-depth source: Keep Frames and per-frame '
                                          'masks render through 8-bit frame files, so this output '
                                          'is 8-bit SDR-tagged. Turn them off for a 10-bit HDR render.')
                    except Exception as _degrade_error:
                        _swallowed("roop/core.py:hdr-extract-notice", _degrade_error, "fallback continued")
                    util.create_temp(v.filename)
                    update_status('Extracting frames...')
                    extraction_ok = ffmpeg.extract_frames(v.filename,v.startframe,v.endframe, fps)
                    if not roop.globals.processing:
                        end_processing('Processing stopped!')
                        return

                    temp_frame_paths = util.get_temp_frame_paths(v.filename)
                    if not temp_frame_paths:
                        # Frame extraction produced no output — ffmpeg likely failed above.
                        # Log and skip this video rather than crashing on temp_frame_paths[0].
                        update_status(f'Frame extraction failed for {os.path.basename(v.filename)}, skipping...')
                        _never_written(v)
                        continue

                    # Save unswapped originals BEFORE run_batch overwrites them in-place.
                    # Needed for both keep_frames mode (Frame Editor) and per-frame mask re-processing.
                    per_frame_masks = getattr(roop.globals, 'mask_per_frame', {})
                    needs_originals = roop.globals.keep_frames or bool(per_frame_masks)
                    if needs_originals:
                        util.save_original_frames(v.filename)
                    process_mgr.run_batch(temp_frame_paths, temp_frame_paths, roop.globals.execution_threads)
                    if not roop.globals.processing:
                        end_processing('Processing stopped!')
                        return

                    # Re-process any frames that have custom per-frame masks.
                    if per_frame_masks:
                        update_status('Applying per-frame masks...')
                        orig_paths = util.get_temp_frame_paths_from_dir(util.get_frames_orig_path(v.filename))
                        _reprocess_custom_mask_frames(
                            temp_frame_paths, orig_paths, per_frame_masks,
                            masking_engine=None,
                            new_clip_text=getattr(roop.globals, '_batch_clip_text', ''),
                            num_swap_steps=getattr(roop.globals, '_batch_num_steps', 1),
                            restore_original_mouth=getattr(roop.globals, '_batch_restore_mouth', False),
                            selected_index=getattr(roop.globals, '_batch_selected_index', 0),
                            use_3d_recon=getattr(roop.globals, '_batch_use_3d_recon', False),
                            use_source_bank=getattr(roop.globals, '_batch_use_source_bank', False),
                            use_frontalization=getattr(roop.globals, '_batch_use_frontalization', False),
                            frontalization_threshold=getattr(roop.globals, '_batch_front_threshold', 25.0),
                            swap_model=getattr(roop.globals, '_batch_swap_model', 'inswapper'),
                            selection_state=getattr(roop.globals, '_batch_selection_state', None),
                            processing_request=getattr(roop.globals, '_batch_processing_request', None),
                        )

                    if roop.globals.wait_after_extraction and temp_frame_paths:
                        extract_path = os.path.dirname(temp_frame_paths[0])
                        util.open_folder(extract_path)
                        input("Press any key to continue...")
                        print("Resorting frames to create video")
                        util.sort_rename_frames(extract_path)                                    
                
                    ffmpeg.create_video(v.filename, v.finalname, fps)
                    if roop.globals.keep_frames:
                        util.move_frames_to_output(v.filename, fps=fps)
                    else:
                        util.delete_temp_frames(temp_frame_paths[0])
                        # If we saved originals only for per-frame mask re-processing (not keep_frames),
                        # clean them up now that the video has been compiled.
                        if per_frame_masks and not roop.globals.keep_frames:
                            orig_dir = util.get_frames_orig_path(v.filename)
                            if os.path.isdir(orig_dir):
                                import shutil as _shutil
                                _shutil.rmtree(orig_dir, ignore_errors=True)
                else:
                    if util.has_extension(v.filename, ['gif']) or util.is_animated_webp(v.filename):
                        skip_audio = True
                    else:
                        skip_audio = roop.globals.skip_audio
                    process_mgr.run_batch_inmem(output_method, v.filename, v.finalname, v.startframe, v.endframe, fps,roop.globals.execution_threads, skip_audio)
                
                # A Stop (React run-bar, Pinokio sidebar, Ctrl-C) must NOT skip the
                # finalization below. By the time run_batch_inmem returns, the writer
                # has already closed and merged its segments into the temp video, so
                # returning here left the user with a nameless, audio-less
                # `<name>__temp.mp4` sitting next to the `.seg####.mp4` parts — the
                # merge "not happening" from the UI's point of view. Instead, mark the
                # run stopped, fall through to mux audio + apply the output template,
                # and only then return.
                stopped = not roop.globals.processing

                video_file_name = v.finalname
                # Defined before the isfile() branch: the failure path below falls
                # through to the status line that references it.
                destination = ''
                _fin = None
                _refused = _failed_pictures(os.path.basename(v.filename), v.endframe - v.startframe)
                if stopped:
                    _refused = ''
                if _refused:
                    from roop import finalize_output
                    _fin = finalize_output.refused(video_file_name, destination, _refused)
                    roop.globals.last_finalize.append(_fin)
                    update_status(f'FAILED {os.path.basename(v.filename)}: {_refused}')
                elif os.path.isfile(video_file_name):
                    if util.has_extension(v.filename, ['gif']) or util.is_animated_webp(v.filename):
                        gifname = util.get_destfilename_from_path(v.filename, roop.globals.output_path, '.gif')
                        destination = util.replace_template(gifname, index=index)
                        pathlib.Path(os.path.dirname(destination)).mkdir(parents=True, exist_ok=True)

                        update_status('Creating final GIF')
                        # Pass fps explicitly so the GIF matches the original source
                        # timing — avoids a lossy re-detect from the intermediate MP4.
                        ffmpeg.create_gif_from_video(video_file_name, destination, target_fps=fps)
                        if os.path.isfile(destination):
                            _remove_file_retry(video_file_name)
                            from roop.segment_writer import forget_merged
                            forget_merged(video_file_name)
                    else:
                        skip_audio = roop.globals.skip_audio
                        destination = final_video_destination(video_file_name, v.filename, index)
                        pathlib.Path(os.path.dirname(destination)).mkdir(parents=True, exist_ok=True)

                        # Dubbing against an uploaded track: mux THAT file's audio
                        # instead of the original clip's. restore_audio only reads
                        # stream 1's audio (-map 1:a:0?), so any file works here.
                        # Stage 17: `override_audio_path` is the ONE place the remux reads its audio from; the legacy
                        # lipsync_enabled + 'upload' + lipsync_audio_path trio is folded into it by
                        # mouth_custody.normalize_payload, and a dub with lip-sync OFF now remuxes too.
                        audio_source = getattr(roop.globals, 'override_audio_path', None) or v.filename
                        # Stage 4: mux (or move), VERIFY the file with an ffprobe header read, and delete the
                        # intermediate only if it passed. This used to be `restore_audio(...)` with its result
                        # ignored and `if os.path.isfile(destination): remove(intermediate)`, so a mux that died
                        # half way deleted the only complete copy and the job still read COMPLETED.
                        from roop import finalize_output
                        from roop import synthetic_label as _synth
                        emit_start, emit_end = v.startframe, v.endframe
                        emit_window = getattr(process_mgr, '_distributed_emit', None)
                        if emit_window is not None:
                            emit_start, emit_end = (v.startframe + i for i in emit_window)
                        _fin = finalize_output.finalize_render(
                            video_file_name, destination,
                            audio_source=None if skip_audio else audio_source,
                            video_source=v.filename,
                            audio_offset_ms=float(getattr(roop.globals, 'audio_offset_ms', 0.0) or 0.0),
                            trim_start=emit_start, trim_end=emit_end,
                            expected_frames=int(emit_end - emit_start),
                            skip_audio=skip_audio, stopped=stopped,
                            # The label goes in through the mux, so Stage 4 verifies the labelled file (a remux
                            # after verification dropped the audio's end edit: 5-21 ms of overrun, 2026-12-08).
                            metadata=_synth.metadata_tags() if _synth.label_enabled() else None)
                        roop.globals.last_finalize.append(_fin)
                        from roop import terminal_dashboard as _dash
                        _full_decode_s = ((_fin.get('full_decode') or {}).get('elapsed_s') or 0)
                        _dash.s4_step('audio remux', _fin.get('mux_s'))
                        _dash.s4_step('output verification', ((_fin.get('verify') or {}).get('probe_ms') or 0) / 1000.0)
                        if _full_decode_s:
                            print(f"[Finalize] mux={(_fin.get('mux_s') or 0):.1f}s full_decode={_full_decode_s:.1f}s", flush=True)
                        _dash.s4_end(ok=bool(_fin.get('ok')))
                        if not _fin['ok']:
                            update_status(f'FINALIZE FAILED for {os.path.basename(destination)}: '
                                          + '; '.join(_fin['problems'])
                                          + (f' - the intermediate video is kept at {video_file_name}'
                                             if _fin.get('kept_intermediate') else ''))
                            destination = ''
                        for _note in _fin.get('notes') or [] if _fin['ok'] else []:
                            update_status(f'[Finalize] {os.path.basename(destination)}: {_note}')
                        if _fin['ok'] and _fin['orphans']:
                            update_status('[Finalize] leftover files of this render: '
                                          + ', '.join(os.path.basename(o) for o in _fin['orphans']))
                    _ledgers = getattr(roop.globals, 'last_face_ledgers', None)
                    if _ledgers and 'output' not in _ledgers[-1]:       # the review list needs to know which file it is about
                        _ledgers[-1].update(output=destination, source=v.filename)
                    # Synthetic-media tag on the file the user receives (after the
                    # A/V remux, which maps the ORIGINAL's metadata and would drop it),
                    # unless Stage 4's mux already wrote it (`labelled`).
                    if destination and os.path.isfile(destination):
                        from roop import synthetic_label
                        if synthetic_label.label_enabled() and not (_fin or {}).get('labelled'):
                            synthetic_label.label_file(destination)
                        # Sign the finalized file only after all media metadata edits are complete.
                        if (_fin is None or _fin.get('ok')) and not defer_provenance:
                            from roop import provenance as _prov
                            from roop.finalize_output import export_receipt
                            from roop.provenance_v2 import publish_local_receipt
                            if not _prov.is_provenance_enabled():
                                raise RuntimeError('Verified output publication requires provenance signing to be enabled.')
                            publish_local_receipt(
                                destination, disclosure=_prov.get_provenance_disclosure(),
                                generator_version='roop-ultimate-v5',
                                settings={'swap_model': str(getattr(
                            roop.globals, '_batch_swap_model', 'inswapper')),
                                          'export': export_receipt(destination)})

                elif is_streaming_only == False and not stopped:
                    update_status(f'Failed processing {os.path.basename(v.finalname)}!')
                    _never_written(v)
                elapsed_time = time() - start_processing
                if stopped:
                    # Partial render: report what was actually saved, skip the runtime
                    # calibration (a truncated run would poison the estimate) and stop
                    # before the remaining queued videos.
                    if destination and os.path.isfile(destination):
                        update_status(f'\nStopped after {elapsed_time:.2f} secs — partial output saved as '
                                      f'{os.path.basename(destination)}')
                    end_processing('Processing stopped!')
                    return
                average_fps = (v.endframe - v.startframe) / max(elapsed_time, 1e-3)     # one clock tick can read as 0 s
                update_status(f'\nProcessing {os.path.basename(destination or v.filename)} took {elapsed_time:.2f} secs, {average_fps:.2f} frames/s')
                # The auto-tuner reads this rather than parsing the line above:
                # models are loaded and warmed before start_processing, so this
                # is the render's own rate, and the swap count is its guard.
                from roop.model_lifecycle import bound_provider
                from roop.procmgr_runtime import AUDIT_FRAME_FAILED, _audit
                roop.globals.last_render_timing = {
                    'provider': bound_provider('faceswap'),
                    # Written untouched, though the swap count above already had them.
                    'failed_frames': int(_audit.get(AUDIT_FRAME_FAILED, 0)),
                    'frames': int(v.endframe - v.startframe),
                    'elapsed': float(elapsed_time),
                    'fps': float(average_fps),
                    'swaps': int((getattr(process_mgr, 'total_swaps', 0) - _swaps_before)
                                 - (getattr(process_mgr, 'total_withheld', 0) - _withheld_before)),
                    'output': destination,
                }
                # Fold this run into the learned runtime estimator. Signature =
                # settings (stashed at run start) + measured face-density bucket
                # (avg faces/frame for THIS video). Guarded — never fatal.
                try:
                    from roop import runtime_calib
                    frames = v.endframe - v.startframe
                    base_sig = getattr(roop.globals, '_run_signature', None)
                    if base_sig:
                        swaps = getattr(process_mgr, 'total_swaps', 0) - _swaps_before
                        avg_faces = swaps / max(1, frames)
                        sig = runtime_calib.with_density(
                            base_sig, runtime_calib.density_bucket(avg_faces))
                        runtime_calib.record(sig, frames, elapsed_time * 1000.0)
                except Exception as _degrade_error:
                    _swallowed("roop/core.py:1606", _degrade_error, "fallback continued")
                    pass
                from roop import terminal_dashboard as _dash
                _dash.end_job(ok=is_streaming_only or bool(destination))
                import gc
                gc.collect()
                try:
                    if torch.cuda.is_available():
                        with torch.cuda.device(roop.globals.cuda_device_id):
                            torch.cuda.empty_cache()
                except Exception as _degrade_error:
                    _swallowed("roop/core.py:1614", _degrade_error, "fallback continued")
                    pass
        end_processing('Finished')
    except Exception as exc:
        try:
            from roop import crash_autopsy, watchdog
            bcrumb = watchdog.get_active_breadcrumb()
            crash_autopsy.generate_crash_report(
                exc,
                job_id=bcrumb.get("job_id"),
                stage=bcrumb.get("stage", "Stage 3 (Batch Processing)"),
                frame_idx=bcrumb.get("frame_idx"),
                segment_idx=bcrumb.get("segment_idx"),
            )
        except Exception:
            pass
        raise
    finally:
        # Guarantee the run is marked finished even if an exception escaped
        # batch_process (e.g. the legacy Gradio caller has no finally), so a
        # later Ctrl-C / window-close never waits on a batch that is gone.
        keep_awake.release()
        from roop import terminal_dashboard
        terminal_dashboard.end_job(ok=False)     # no-op unless an exception left the panel open
        roop.globals.batch_active = False
        if '_batch_gc_was_enabled' in locals() and _batch_gc_was_enabled:
            import gc
            gc.enable()


def final_video_destination(temp_video: str, source_path: str, index: int = 0) -> str:
    """Where the finished video of `source_path` is written.

    A queue slice of a split render (Batch Matrix "split into N", `roop.globals._segment_spec`)
    is named by its position and range, never by the output template: the template knows neither,
    so slices collided and only the last survived. A project's fixed output name applies to the
    first file; everything else goes through the output template."""
    segment_spec = getattr(roop.globals, '_segment_spec', None)
    if segment_spec is not None:
        from roop import segment_output
        dest = segment_output.segment_destination(
            roop.globals.output_path, segment_spec, os.path.splitext(temp_video)[1])
        segment_output.assert_safe_segment_destination(dest, util.replace_template(temp_video, index=index))
        return dest
    fixed_output = getattr(roop.globals, '_project_output_file', None)
    if fixed_output and index == 0:
        return os.path.join(roop.globals.output_path, fixed_output)
    return util.replace_template(temp_video, index=index)


def ensure_video_encoder() -> bool:
    """Job-start encoder pre-flight. True when ``roop.globals.video_encoder`` can encode.

    A configured NVENC encoder that cannot start (sessions saturated by other applications, out of memory, no
    NVIDIA device) used to abort the job here. Its Intel QuickSync counterpart is now tried first, for THIS render
    only and for the whole file -- never per segment: stream-copy joining of two different encoders' segments
    drops frames with exit code 0 (``roop/qsv_encode.py``). Config is not touched.
    """
    from roop.ffmpeg_writer import probe_encoder
    from roop import qsv_encode
    choice = qsv_encode.choose_encoder(roop.globals.video_encoder, roop.globals.video_quality, probe_encoder)
    if choice.ok:
        if choice.swapped:
            roop.globals.video_encoder = choice.codec
            update_status(choice.message)
        return True
    update_status(f"Video encoder '{roop.globals.video_encoder}' is not working, aborting. {choice.message}")
    return False


def end_processing(msg:str):
    from roop import keep_awake
    from roop import terminal_dashboard
    keep_awake.release()
    terminal_dashboard.end_job(ok=(msg == 'Finished'))     # idempotent: its closing lines print before the status line
    update_status(msg)
    roop.globals.target_folder_path = None
    release_resources()
    # Encode fully wound down (writers closed, output finalized). Clear last so a
    # terminal Ctrl-C waiting in destroy() only proceeds once the file is safe.
    roop.globals.batch_active = False


def finalize_active_batch(timeout: float = 120.0) -> bool:
    """Signal any in-progress batch to stop and wait (up to *timeout* seconds) for
    the encode thread to finalize the output video — i.e. close the ffmpeg writer
    so its trailer (moov atom) is written and the file stays playable.

    Shared by every abrupt-exit path (Ctrl-C via destroy(), and the Windows
    console-close handler). Returns True if the batch finished finalizing within
    the timeout. Safe to call when nothing is running (returns True immediately)."""
    if not roop.globals.batch_active:
        return True
    roop.globals.pause = False
    roop.globals.processing = False
    deadline = time() + timeout
    while roop.globals.batch_active and time() < deadline:
        _time.sleep(0.1)
    return not roop.globals.batch_active


def destroy() -> None:
    # Ctrl-C in the terminal lands here (SIGINT handler, see parse_args). If a
    # batch is mid-encode, do NOT hard-exit — that would kill the background
    # encode thread with ffmpeg's pipe still open, leaving a truncated/unplayable
    # output (no moov atom). Instead mirror the UI Stop: signal a graceful stop
    # and wait for the worker to finalize the output video before tearing down.
    if roop.globals.batch_active:
        print('\nStopping — finalizing output video, please wait...')
        if finalize_active_batch(timeout=120):
            print('Output video finalized.')
        else:
            print('Timed out waiting for finalize; exiting anyway.')
    if roop.globals.target_path:
        util.clean_temp(roop.globals.target_path)
    release_resources()
    sys.exit()


# Keeps the ctypes callback alive for the process lifetime (SetConsoleCtrlHandler
# stores only a raw pointer; letting Python GC it would crash on the next event).
_console_handler_ref = None


def install_console_close_handler() -> None:
    """Windows only: finalize the output video when the console window is closed
    with the X button (CTRL_CLOSE_EVENT) or on logoff/shutdown. The OS gives a
    close handler only a few seconds before force-killing the process, so the wait
    is short — enough to flush ffmpeg's trailer in the common case, which is all
    that's needed for the file to be playable. Ctrl-C / Ctrl-Break are left to the
    Python SIGINT handler (destroy) so they aren't handled twice."""
    global _console_handler_ref
    if sys.platform != 'win32' or _console_handler_ref is not None:
        return
    try:
        import ctypes
        from ctypes import wintypes
    except Exception as _degrade_error:
        _swallowed("roop/core.py:1693", _degrade_error, "fallback continued")
        return

    CTRL_CLOSE_EVENT = 2
    CTRL_LOGOFF_EVENT = 5
    CTRL_SHUTDOWN_EVENT = 6
    HANDLER_ROUTINE = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

    def _handler(ctrl_type):
        if ctrl_type in (CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT):
            if roop.globals.batch_active:
                try:
                    print('\nWindow closing — finalizing output video...')
                except Exception as _degrade_error:
                    _swallowed("roop/core.py:1706", _degrade_error, "fallback continued")
                    pass
                # Bounded to stay inside the OS kill window (~5s); the frames are
                # already encoded, so writing the trailer is fast in practice.
                finalize_active_batch(timeout=4.0)
            return True   # handled; the OS terminates the process afterwards
        return False      # Ctrl-C / Ctrl-Break → defer to the SIGINT handler

    try:
        _console_handler_ref = HANDLER_ROUTINE(_handler)
        if not ctypes.windll.kernel32.SetConsoleCtrlHandler(_console_handler_ref, True):
            _console_handler_ref = None
    except Exception as _degrade_error:
        _swallowed("roop/core.py:1718", _degrade_error, "fallback continued")
        _console_handler_ref = None


def print_startup_banner() -> None:
    import psutil
    import platform
    import torch
    import onnxruntime as ort
    
    cfg = roop.globals.CFG
    if not cfg:
        return
        
    print("=" * 75)
    print("      ⚡ ROOP ULTIMATE - CORE INITIALIZATION GATEWAY ⚡")
    print("=" * 75)
    print(f"  [System Host] OS: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"  [Environment] Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | ONNX Runtime: {ort.__version__}")
    
    # CPU Diagnostics
    logical_cores = psutil.cpu_count(logical=True)
    physical_cores = psutil.cpu_count(logical=False)
    cpu_freq = psutil.cpu_freq()
    freq_str = f" @ {cpu_freq.current/1000:.2f}GHz" if cpu_freq else ""
    virtual_mem = psutil.virtual_memory()
    total_ram_gb = virtual_mem.total / (1024 ** 3)
    free_ram_gb = virtual_mem.available / (1024 ** 3)
    print(f"  [CPU Hardware] {physical_cores} Cores ({logical_cores} Threads){freq_str} | Total RAM: {total_ram_gb:.2f} GB (Available: {free_ram_gb:.2f} GB)")
    
    # GPU Diagnostics
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(roop.globals.cuda_device_id)
        try:
            free_vram_bytes, total_vram_bytes = torch.cuda.mem_get_info(roop.globals.cuda_device_id)
            total_vram_gb = total_vram_bytes / (1024 ** 3)
            free_vram_gb = free_vram_bytes / (1024 ** 3)
            vram_str = f"Total VRAM: {total_vram_gb:.2f} GB | Free VRAM: {free_vram_gb:.2f} GB"
        except Exception as _degrade_error:
            _swallowed("roop/core.py:1756", _degrade_error, "fallback continued")
            vram_str = "VRAM: Detection Failed (driver context conflict)"
        print(f"  [GPU Hardware] Active CUDA Device: ID {roop.globals.cuda_device_id} - '{gpu_name}'")
        print(f"                 {vram_str}")
    else:
        print("  [GPU Hardware] Active CUDA Device: None (CPU Only)")
        
    backend = diagnostic_report(roop.globals.cuda_device_id,
                                getattr(cfg, 'provider', None))
    print(f"  [ONNX Backend] Available Providers: {backend['available_providers']}")
    print(f"  [ONNX Backend] AUTO validated chain: {backend['resolved']}")
    if backend['configured'] != 'auto':
        print(f"  [ONNX Backend] Requested override: {backend['configured']}")
    
    # Session Configuration Settings
    print("-" * 75)
    print(f"  [Active Configuration]")
    print(f"   - Max Processing Threads : {cfg.max_threads}")
    print(f"   - Memory Cap Limit (GB) : {cfg.memory_limit if cfg.memory_limit > 0 else 'Unlimited'}")
    print(f"   - Default Swap Model     : {cfg.swap_model}")
    print(f"   - Face Detection Grid    : {getattr(cfg, 'face_detector_size', '640')}px")
    print(f"   - Face Detector Threshold: {getattr(cfg, 'face_detector_threshold', 0.60):.2f}")
    print(f"   - Temp Folder Location   : {'System OS Temp' if cfg.use_os_temp_folder else 'Local Project Root'}")
    print("=" * 75)
    print("  Booting local FastAPI Swapping Gateway daemon thread...")
    print("=" * 75)


def run() -> None:
    from roop.startup_state_machine import (
        StartupPhase,
        get_startup_state_machine,
        execute_config_load,
    )
    sm = get_startup_state_machine()
    parse_args()
    sm.execute_phase(StartupPhase.CONFIG_LOAD, execute_config_load, 'config.yaml')
    roop.globals.CFG = apply_provider_override(Settings('config.yaml'))
    roop.globals.cuda_device_id = roop.globals.startup_args.cuda_device_id
    roop.globals.execution_threads = roop.globals.CFG.max_threads
    roop.globals.video_encoder = roop.globals.CFG.output_video_codec
    roop.globals.video_quality = roop.globals.CFG.video_quality
    roop.globals.max_memory = roop.globals.CFG.memory_limit if roop.globals.CFG.memory_limit > 0 else None
    project_action = getattr(roop.globals.startup_args, 'project', None) and (
            getattr(roop.globals.startup_args, 'render', False)
            or getattr(roop.globals.startup_args, 'relink', None)
            or getattr(roop.globals.startup_args, 'export_fcpxml', None)
            or getattr(roop.globals.startup_args, 'export_edl', None)
            or getattr(roop.globals.startup_args, 'scene_detect', False)
    )
    if project_action and not getattr(roop.globals.startup_args, 'render', False):
        from roop.project_render import run_project_cli
        raise SystemExit(run_project_cli(roop.globals.startup_args, roop.globals.CFG))
    if not pre_check():
        return
    if project_action:
        from roop.project_render import run_project_cli
        raise SystemExit(run_project_cli(roop.globals.startup_args, roop.globals.CFG))
    if getattr(roop.globals.startup_args, 'benchmark', False):
        # Placed AFTER CFG and the runtime globals are established, so the
        # benchmark measures the user's real configuration -- and BEFORE the
        # UI starts, so it is not sharing the GPU with a server.
        if getattr(roop.globals.startup_args, 'benchmark_mode', 'quick') == 'regression':
            from roop.benchmark.regression import run_regression_from_args
            raise SystemExit(run_regression_from_args(roop.globals.startup_args))
        from roop.benchmark.ui_dashboard import run_cli_benchmark
        raise SystemExit(run_cli_benchmark(
            faces=getattr(roop.globals.startup_args, 'benchmark_faces', '1'),
            mode=getattr(roop.globals.startup_args, 'benchmark_mode', 'quick'),
            apply_result=getattr(roop.globals.startup_args, 'benchmark_apply', False)))
    if roop.globals.startup_args.server_share:
        roop.globals.CFG.server_share = True
    source_reference_path = getattr(roop.globals.startup_args, 'source_reference_path', None)
    if source_reference_path:
        try:
            path = os.path.abspath(source_reference_path)
            source_paths = ([os.path.join(path, name) for name in sorted(os.listdir(path))]
                            if os.path.isdir(path) else [path])
            from source_gallery import add_reference_folder
            add_reference_folder(source_paths)
            print(f"[Source] loaded multi-shot reference from {path}")
        except Exception as exc:
            # Starting the UI remains useful if a path was stale; make the
            # failure explicit instead of silently swapping with no identity.
            print(f"[Source] could not load --source {source_reference_path!r}: {exc}")
    print_startup_banner()
    main.run()
