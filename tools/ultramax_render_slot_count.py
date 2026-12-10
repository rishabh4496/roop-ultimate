"""Regression render (300 frames, threads 20) with UltraMax forced onto every face and its
UltraMaxCudaSlot calls counted (calls, threads, slots, errors, non-finite raw outputs).
The stock regression run never calls UltraMax.Run() under the live restorer bypass; see
CUDA_EXECUTION_POLICY.md, "UltraMax slot pool". The render lands in .roop/regression/runs/.
Usage: <app venv python> tools/ultramax_render_slot_count.py   (compare renders: tools/compare_render_frames.py)"""
import os
import sys
import threading

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app')
sys.path.insert(0, APP)
os.chdir(APP)

from roop.processors import ultramax_cuda_slot as ucs

stats = {'cuda': 0, 'numpy': 0, 'threads': set(), 'slots': set(), 'nonfinite_in': 0, 'errors': []}
lock = threading.Lock()
_cuda, _np = ucs.UltraMaxCudaSlot.infer_cuda, ucs.UltraMaxCudaSlot.infer_numpy


def infer_cuda(self, inp, fidelity_w=0.5, out_buffer=None):
    try:
        out = _cuda(self, inp, fidelity_w, out_buffer)
    except Exception as e:
        with lock:
            stats['errors'].append(repr(e))
        raise
    with lock:
        stats['cuda'] += 1
        stats['threads'].add(threading.get_ident())
        stats['slots'].add(id(self))
        # the raw ORT output, before the slot's nan_to_num
        if not bool(__import__('torch').isfinite(self._static_out).all()):
            stats['nonfinite_in'] += 1
    return out


def infer_numpy(self, inp, fidelity_w=0.5):
    with lock:
        stats['numpy'] += 1
    return _np(self, inp, fidelity_w)


ucs.UltraMaxCudaSlot.infer_cuda = infer_cuda
ucs.UltraMaxCudaSlot.infer_numpy = infer_numpy

import roop.processors.Enhance_UltraMax as UMmod
_run, _init = UMmod.Enhance_UltraMax.Run, UMmod.Enhance_UltraMax.Initialize
stats['run'] = 0; stats['init'] = 0; stats['pids'] = set()
def Run(self, *a, **k):
    with lock:
        stats['run'] += 1
    return _run(self, *a, **k)
def Initialize(self, *a, **k):
    with lock:
        stats['init'] += 1
    return _init(self, *a, **k)
UMmod.Enhance_UltraMax.Run = Run
UMmod.Enhance_UltraMax.Initialize = Initialize
import traceback
# Force UltraMax onto every face: the live config's auto_bypass_restorer_native_swap sends every
# face <= 320 px (all of the regression clip's) to a DoG unsharp mask instead.
import roop.smart_restorer_bypass as _srb
_srb.should_bypass_restorer = lambda *a, **k: False

from roop.benchmark.regression import run_regression_cli
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument('--frames', type=int, default=300)
_ap.add_argument('--clip', default=None, help='default: the regression benchmark clip')
_ap.add_argument('--threads', type=int, default=20)
_args = _ap.parse_args()
rc = run_regression_cli(frames=_args.frames, clip=_args.clip, threads=_args.threads)
print(f"[um-count] Run={stats['run']} Initialize={stats['init']} pid={os.getpid()}", flush=True)
print(f"[slot-count] infer_cuda={stats['cuda']} infer_numpy={stats['numpy']} "
      f"threads={len(stats['threads'])} slots={len(stats['slots'])} "
      f"raw_nonfinite={stats['nonfinite_in']} errors={len(stats['errors'])} {stats['errors'][:3]} rc={rc}",
      flush=True)
