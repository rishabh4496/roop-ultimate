"""UltraMax Run() parity harness: one provider arm per process.

usage: <app python> tools/ultramax_slot_parity.py <tensorrt|cuda> <out.npz>  (env UM_FID, ROOP_ENHANCER_GRAPH)
Compare runs with tools/ultramax_slot_compare.py. 2026-12-10 UltraMax slot parity (CUDA_EXECUTION_POLICY.md).
Saves single-thread outputs for 12 real crops, then the same crops through 4
threads x 3 rounds (shuffled), plus timings and the route the enhancer took.
"""
import os
import sys
import time
import random
import threading

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app')
for p in (APP, os.path.join(APP, 'tests')):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(APP)
import fixtures
os.environ.setdefault('ROOP_TRT_POOL', '2')

import numpy as np
import cv2
import angle_bench as ab

provider, out_path = sys.argv[1], sys.argv[2]
g = ab.init_pipeline(provider, 'realswap', 'UltraMax', 'mask_realityux', 0.0)
g.codeformer_fidelity = float(os.environ.get("UM_FID", "0.5"))

from roop.processors.Enhance_UltraMax import Enhance_UltraMax

cap = cv2.VideoCapture(fixtures.clip('inverted/s1.mp4'))
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
crops = []
for f in np.linspace(50, max(60, n - 50), 12).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
    ok, frm = cap.read()
    if ok:
        h, w = frm.shape[:2]
        crops.append(cv2.resize(frm[h // 6:h * 5 // 6, w // 4:w * 3 // 4], (256, 256)))
cap.release()
print(f"{len(crops)} crops", flush=True)

um = Enhance_UltraMax()
um.Initialize({'devicename': 'cuda', 'pool_size': 2})
print('providers', um.session.get_providers(), 'graphed', um.graphed,
      'pool', None if um.pool is None else getattr(um.pool, 'size', '?'), flush=True)

def run(c):
    out, sf = um.Run(None, None, c)
    return np.asarray(out).copy()

for _ in range(6):
    run(crops[0])

t0 = time.perf_counter()
single = [run(c) for c in crops]
t_single = (time.perf_counter() - t0) / len(crops) * 1000

work = [(i, r) for r in range(3) for i in range(len(crops))]
random.Random(7).shuffle(work)
multi = {}
errs = []
lock = threading.Lock()
it = iter(work)

def worker():
    while True:
        with lock:
            try:
                i, r = next(it)
            except StopIteration:
                return
        try:
            o = run(crops[i])
        except Exception as e:
            errs.append(repr(e)); continue
        with lock:
            multi[(i, r)] = o

t0 = time.perf_counter()
ths = [threading.Thread(target=worker) for _ in range(4)]
[t.start() for t in ths]
[t.join() for t in ths]
t_multi = (time.perf_counter() - t0) / len(work) * 1000

worst = 0.0
for (i, r), o in multi.items():
    d = np.abs(o.astype(np.int16) - single[i].astype(np.int16))
    worst = max(worst, float(d.mean()))
print(f"single {t_single:.2f} ms/face, 4 threads {t_multi:.2f} ms/face (wall per face)")
print(f"multi-vs-single worst mean abs diff {worst:.4f}/255, errors {len(errs)} {errs[:3]}")
print('summary:', um.cost_summary(), flush=True)
np.savez_compressed(out_path, single=np.stack(single),
                    multi=np.stack([multi[k] for k in sorted(multi)]),
                    keys=np.array(sorted(multi)), t_single=t_single, t_multi=t_multi)
um.Release()
