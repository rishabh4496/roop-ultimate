"""parity_stage2.py <ref.stage2.npz> <new.stage2.npz> [--frames N]
Compare two Stage 2 hand-off sidecars (the pre-pass result: every face of every frame, the track
assignments, the plan). Criteria from the Phase 2 brief: identical face count and track structure,
bbox IoU >= 0.995, landmark L2 < 0.5 px. Also reports embedding cosine and the det score delta.
Run with the app's python from the app dir."""
import sys, os, json
import numpy as np

sys.path.insert(0, r"G:\pinokio\api\roop-ultimate\app")
os.chdir(r"G:\pinokio\api\roop-ultimate\app")
from roop import stage_cache as sc


def load(path):
    r = sc.SidecarReader(path)
    meta = r.meta
    first = int(meta["frame_start"])
    last = int(meta["covered_abs"])
    faces = sc.read_faces(r, meta["faces"], first, last, first)
    assignments = {int(f): e for f, e in meta["assignments"]}
    plan = meta["plan"]
    shots = meta.get("shots")
    r.close()
    return faces, assignments, plan, shots, meta


def arr(face, name):
    v = getattr(face, name, None)
    if v is None and isinstance(face, dict):
        v = face.get(name)
    return None if v is None else np.asarray(v, dtype=np.float64)


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    ref_p, new_p = sys.argv[1], sys.argv[2]
    ref, ref_as, ref_plan, ref_shots, ref_meta = load(ref_p)
    new, new_as, new_plan, new_shots, new_meta = load(new_p)
    out = {}
    out["frames_with_faces"] = (len(ref), len(new))
    out["frame_sets_equal"] = sorted(ref) == sorted(new)
    out["face_counts_equal_per_frame"] = all(len(ref[f]) == len(new.get(f, [])) for f in ref)
    out["total_faces"] = (sum(len(v) for v in ref.values()), sum(len(v) for v in new.values()))
    out["plan_equal"] = ref_plan == new_plan
    out["shots_equal"] = ref_shots == new_shots
    out["assignments_equal"] = json.dumps(ref_as, sort_keys=True, default=str) == json.dumps(new_as, sort_keys=True, default=str)
    out["assignment_frames"] = (len(ref_as), len(new_as))
    ious, lm_l2, kps_l2, cos, dscore = [], [], [], [], []
    attr_missing = set()
    for f in sorted(set(ref) & set(new)):
        a_faces, b_faces = ref[f], new[f]
        used = set()
        for a in a_faces:
            ba = arr(a, "bbox")
            best, bj = -1.0, None
            for j, b in enumerate(b_faces):
                if j in used:
                    continue
                bb = arr(b, "bbox")
                if ba is None or bb is None:
                    continue
                v = iou(ba, bb)
                if v > best:
                    best, bj = v, j
            if bj is None:
                continue
            used.add(bj)
            b = b_faces[bj]
            ious.append(best)
            for name, dst in (("landmark_2d_106", lm_l2), ("landmark_3d_68", lm_l2), ("kps", kps_l2)):
                x, y = arr(a, name), arr(b, name)
                if x is None or y is None:
                    attr_missing.add(name)
                    continue
                x2, y2 = x[..., :2], y[..., :2]
                dst.append(float(np.linalg.norm(x2 - y2, axis=-1).max()))
            ea, eb = arr(a, "embedding"), arr(b, "embedding")
            if ea is not None and eb is not None:
                cos.append(float(ea @ eb / (np.linalg.norm(ea) * np.linalg.norm(eb) + 1e-12)))
            sa, sb = arr(a, "det_score"), arr(b, "det_score")
            if sa is not None and sb is not None:
                dscore.append(float(abs(sa - sb)))

    def stat(name, xs, worst):
        if not xs:
            out[name] = None
            return
        xs = np.asarray(xs)
        out[name] = {"n": int(xs.size), "min" if worst == "min" else "max": float(xs.min() if worst == "min" else xs.max()),
                     "mean": float(xs.mean())}

    stat("bbox_iou", ious, "min")
    stat("landmark_max_point_l2_px", lm_l2, "max")
    stat("kps_max_point_l2_px", kps_l2, "max")
    stat("embedding_cosine", cos, "min")
    stat("det_score_abs_delta", dscore, "max")
    out["attrs_missing"] = sorted(attr_missing)
    ok = (out["frame_sets_equal"] and out["face_counts_equal_per_frame"] and out["plan_equal"]
          and out["assignments_equal"] and out["bbox_iou"] and out["bbox_iou"]["min"] >= 0.995
          and (not out["landmark_max_point_l2_px"] or out["landmark_max_point_l2_px"]["max"] < 0.5))
    out["PARITY_OK(brief criteria)"] = bool(ok)
    for k, v in out.items():
        print(f"  {k}: {v}")


main()
