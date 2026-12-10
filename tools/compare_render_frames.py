"""Frame-by-frame mean/max abs diff of two renders, plus a row-banding check. usage: A.mp4 B.mp4 [label]"""
import sys
import cv2
import numpy as np

a, b = cv2.VideoCapture(sys.argv[1]), cv2.VideoCapture(sys.argv[2])
means, maxes, band = [], [], 0
n = 0
while True:
    ok1, f1 = a.read()
    ok2, f2 = b.read()
    if not (ok1 and ok2):
        break
    d = np.abs(f1.astype(np.int16) - f2.astype(np.int16))
    means.append(float(d.mean()))
    maxes.append(int(d.max()))
    rows = d.mean(axis=(1, 2))
    if rows.max() > 8 * max(float(np.median(rows)), 0.5) and rows.max() > 4:
        band += 1
    n += 1
m = np.array(means)
print(f"{sys.argv[3] if len(sys.argv) > 3 else ''}: {n} frames  mean {m.mean():.4f}/255  "
      f"p99 frame {np.percentile(m, 99):.4f}  worst frame {m.max():.4f}  max px {max(maxes)}  "
      f"banded frames {band}")
