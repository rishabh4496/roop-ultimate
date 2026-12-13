"""Stage 5: detail (sharpness) of saved gate outputs, the other half of a flicker trade.

    app/env/Scripts/python.exe tools/stage5_detail.py GATE_DIR label [label ...]

For each arm's output video (GATE_DIR/<label>/*.mp4) and the gate clip, inside the source face boxes
(GATE_DIR/../stage5_gate_boxes.json): the mean absolute high band (gray - GaussianBlur(sigma 1.5)), i.e. how much
fine detail the face carries per frame, and the same on the source. A smoothing filter that kills flicker by
blurring shows up here as a lower `detail_out`; one that only removes frame-to-frame change keeps it.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np


def detail(path, boxes):
    cap = cv2.VideoCapture(path)
    vals, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok or i >= len(boxes):
            break
        for b in boxes[i]:
            x1, y1, x2, y2 = [max(0, int(v)) for v in b]
            if x2 - x1 < 64 or y2 - y1 < 64:
                continue
            g = cv2.cvtColor(f[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
            vals.append(float(np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5)).mean()))
        i += 1
    cap.release()
    return round(float(np.mean(vals)), 4) if vals else None


def main():
    gate = sys.argv[1]
    root = os.path.dirname(os.path.abspath(gate))
    boxes = json.load(open(os.path.join(root, "stage5_gate_boxes.json")))
    src = detail(os.path.join(root, "stage5_gate_clip.mp4"), boxes)
    print(json.dumps({"label": "source", "detail": src}), flush=True)
    for label in sys.argv[2:]:
        outs = sorted(glob.glob(os.path.join(gate, label, "*.mp4")))
        if not outs:
            continue
        d = detail(outs[-1], boxes)
        rec = {"label": label, "detail": d}
        jp = os.path.join(gate, label + ".json")
        if os.path.isfile(jp):
            r = json.load(open(jp))
            r["detail_out"], r["detail_src"] = d, src
            json.dump(r, open(jp, "w"), indent=1)
            rec["flicker_excess"] = r.get("flicker_excess")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
