"""Calibrate the per-GPU quality check (roop/aux_canary.py) for the models that had none.

For each model: the app's TensorRT mixed engine and its TensorRT FP32 engine are run on the check's
own synthetic inputs and compared with the check's reference (CUDA or CPU FP32), with the metrics
the check reads. Two wrong-output controls show where a broken engine lands: the output for the
OTHER input (a wrong picture), and all zeros (a collapsed engine). A floor belongs between the
worst healthy mixed engine and the best control.

    app/env/Scripts/python.exe tools/calibrate_aux_canary_2026_12_06.py --out calib.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "app"
for p in (str(APP), str(APP / "tests"), str(REPO / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

# stem -> (provider key, model file under app/models)
MODELS = {
    "xseg_3": ("masking:xseg3", "xseg_3.onnx"),
    "face_occluder": ("masking:occluder", "face_occluder.onnx"),
    "resnet18": ("masking:bisenet", "resnet18.onnx"),
    "codeformerv0.1": ("codeformer", "CodeFormer/CodeFormerv0.1.onnx"),
    "det_10g": ("recognition:buffalo_l", "buffalo_l/det_10g.onnx"),
    "retinaface_10g": ("face_detection:10g", "retinaface_10g.onnx"),
    "retinaface_r50": ("face_detection:r50", "retinaface_r50.onnx"),
    "yoloface_8n": ("face_detection:yoloface", "yoloface_8n.onnx"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import angle_bench as ab
    ab.init_pipeline("tensorrt", "hyperswap", None, None, sync_config=True)
    import numpy as np
    import onnxruntime as ort
    import roop.globals
    from roop import aux_canary as ac
    from roop.precision_policy import providers_for
    from roop.processors import codeformer_w32
    from roop.utilities import get_onnx_session_options

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    rows = []
    for stem, (key, rel) in MODELS.items():
        if only and stem not in only:
            continue
        if stem not in ac.SPECS:
            print(f"[calib] {stem}: no spec in aux_canary.SPECS", flush=True)
            continue
        spec = ac.SPECS[stem]
        model = str(APP / "models" / rel)
        if stem.startswith("codeformer"):
            model = codeformer_w32.model_for(model)
        eps = list(roop.globals.execution_providers)
        row = {"stem": stem, "kind": spec.kind}
        try:
            sessions = {}
            for prec in ("mixed", "fp32"):
                chain, _ = providers_for(key, eps, model, requested=prec)
                s = ort.InferenceSession(model, get_onnx_session_options(), providers=chain)
                s.disable_fallback()
                sessions[prec] = s
                row[f"{prec}_provider"] = s.get_providers()[0]
            feeds = ac.build_feeds(stem, sessions["mixed"])
            ref = ac._make_reference(stem, model)
            every = spec.kind == "detector"

            def out(sess, feed):
                if every:
                    return sess.run(None, feed)
                return sess.run(ac._first_output(sess), feed)[0]
            crop = ac._shape_hw(sessions["mixed"], spec.size)[0]
            refs = [out(ref, f) for f in feeds]
            for prec, sess in sessions.items():
                got = [out(sess, f) for f in feeds]
                row[prec] = [ac.compare(stem, g, r, crop) for g, r in zip(got, refs)]
                if prec == "mixed":
                    # controls: the other input's output (a wrong picture) and all zeros (collapsed)
                    row["control_wrong"] = [ac.compare(stem, got[1 - i], refs[i], crop) for i in range(len(refs))]
                    zero = [[np.zeros_like(x) for x in g] if every else np.zeros_like(g) for g in got]
                    row["control_zero"] = [ac.compare(stem, z, r, crop) for z, r in zip(zero, refs)]
            row["judged_mixed"] = [ac.judge(stem, m) for m in row["mixed"]]
            row["judged_wrong"] = [ac.judge(stem, m) for m in row["control_wrong"]]
            row["judged_zero"] = [ac.judge(stem, m) for m in row["control_zero"]]
            del sessions, ref
        except Exception as exc:
            import traceback
            traceback.print_exc()
            row["failed"] = f"{type(exc).__name__}: {exc}"[:400]
        print("[calib]", json.dumps(row, default=lambda v: round(float(v), 6)), flush=True)
        rows.append(row)
        if args.out:
            Path(args.out).write_text(json.dumps({"rows": rows}, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
