"""Compare two um_parity npz files: per-crop single-thread mean/max abs diff, and
each file's own multi-thread-vs-single consistency, plus a stripe check.
usage: python tools/ultramax_slot_compare.py A.npz B.npz [label]"""
import sys
import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else ''

def stats(x, y):
    d = np.abs(x.astype(np.int16) - y.astype(np.int16))
    return float(d.mean()), int(d.max())

per = [stats(a['single'][i], b['single'][i]) for i in range(len(a['single']))]
means = [m for m, _ in per]
print(f"{label}: single A vs B mean abs diff: mean {np.mean(means):.4f} worst {max(means):.4f} "
      f"max px {max(x for _, x in per)}  (t_single {float(a['t_single']):.1f} vs {float(b['t_single']):.1f} ms; "
      f"4-thr {float(a['t_multi']):.1f} vs {float(b['t_multi']):.1f} ms)")

for name, f in (('A', a), ('B', b)):
    worst = 0.0
    for k, o in zip(f['keys'], f['multi']):
        worst = max(worst, stats(o, f['single'][int(k[0])])[0])
    print(f"  {name} multi vs own single worst mean diff {worst:.4f}")

# stripe check: row-wise mean abs diff profile; stripes show as periodic rows far above the median
for i in range(len(a['single'])):
    d = np.abs(a['single'][i].astype(np.int16) - b['single'][i].astype(np.int16)).mean(axis=(1, 2))
    if d.max() > 8 * max(np.median(d), 0.5):
        print(f"  crop {i}: row diff max {d.max():.2f} vs median {np.median(d):.2f}  <- banding?")
