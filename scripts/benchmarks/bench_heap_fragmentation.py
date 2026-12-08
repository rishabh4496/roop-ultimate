"""How much does a fragmented process heap slow numpy alloc/free?  (roop/segment_heap.py)

Interleaves long-lived blocks of NT-heap "large" sizes (16-480 KB) with freed ones, then times
alloc+free of the array shapes a 720p per-face pipeline makes. Run it under both interpreters:

    app/env/Scripts/python.exe          scripts/benchmarks/bench_heap_fragmentation.py 1200
    app/env/Scripts/python_segheap.exe  scripts/benchmarks/bench_heap_fragmentation.py 1200

(The second needs _ROOP_SEGMENT_HEAP_CHILD=1 so it registers conda's DLL folder; the script
does that itself.) 2026-12-08, i9-14900K, ns per alloc+free at 0 / 1200 / 2400 MB:
NT heap 329 / 3,246 / 7,383; segment heap 406 / 505 / 471.

argv[1]: MB of long-lived blocks (0 = fresh heap). Uses about twice that in RAM.
"""
import os
import random
import sys
import time

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app")
sys.path.insert(0, os.path.abspath(APP))
os.environ.setdefault("_ROOP_SEGMENT_HEAP_CHILD", "1")
from roop import segment_heap  # noqa: E402

segment_heap.prepare_child()
import numpy as np  # noqa: E402

frag_mb = int(sys.argv[1]) if len(sys.argv) > 1 else 0
rng = random.Random(1234)
print(f"process heap: {segment_heap.process_heap_kind()}")

keep = []
total = 0
while total < frag_mb * 1024 * 1024:
    batch = [np.empty(rng.randint(16 * 1024, 480 * 1024), np.uint8) for _ in range(64)]
    for i, a in enumerate(batch):
        if i % 3 == 0:
            keep.append(a)
            total += a.nbytes
    del batch
if frag_mb:
    print(f"fragmented: {len(keep)} live blocks, {total / 2**20:.0f} MB")

shapes = [((256, 256, 3), np.uint8), ((256, 256), np.float32), ((128, 128, 3), np.float32),
          ((512, 512), np.uint8), ((320, 320, 3), np.uint8), ((200, 200), np.float32),
          ((64, 64, 3), np.uint8)]
n = 20000
t0 = time.perf_counter()
for i in range(n):
    shp, dt = shapes[i % len(shapes)]
    a = np.empty(shp, dt)
    b = np.empty(shp, dt)
    del a, b
print(f"RESULT frag_mb={frag_mb} ns_per_alloc_free={(time.perf_counter() - t0) / (2 * n) * 1e9:.0f}")
