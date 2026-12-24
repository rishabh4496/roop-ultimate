"""Point tracking against today's face points when the lower face is covered (tracking stage 3).

    app/env/Scripts/python.exe app/tests/bench_point_alignment.py --clips FOLDER [--names d1,d2,d5,d6] [--out FILE]

60 frames of each clip. On frames 15 to 44 a block hides everything below the eyes, once skin-coloured and once black.
The truth is what the face finder says on the same frames WITHOUT the block, so its own wobble is part of every error:
`head_uncovered` shows how much of it is that and the solver, with nothing hidden.

  today            the five points the face finder gives on the covered picture
  B                the finder's 106 points on the covered picture, the lower ones ignored, solved with the 3D head
  A_256, A_384     TAPNext++ from the clear frames on both sides, solved with the 3D head
  head_uncovered   the finder's points without the cover, solved with the 3D head: the floor

Errors: five points in % of the distance between the eyes; roll and yaw in degrees (`face_util.solve_pose_5pt`).
`lower_face_limit`: which value of `hard_spans.LOWER_FACE_LIMIT` finds 90% of the covered frames.
Only the labels given in --names are written, no paths. Needs the owner's approval of TAPNext++ on this PC.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE.parent
sys.path[:0] = [str(HERE), str(APP)]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

FRAMES, C0, C1 = 60, 15, 45
COVERS = {"skin": (120, 150, 200), "black": (0, 0, 0)}


def cover(frame, kps, colour):
    eyes, mouth = kps[:2].mean(0), kps[3:].mean(0)
    h = np.linalg.norm(mouth - eyes)
    down = (mouth - eyes) / h
    side = np.array([-down[1], down[0]])
    top = eyes + down * h * 0.55
    out = frame.copy()
    corners = [top - side * 1.6 * h, top + side * 1.6 * h]
    corners += [corners[1] + down * 1.6 * h, corners[0] + down * 1.6 * h]
    cv2.fillPoly(out, [np.array(corners).astype(np.int32)], colour)
    return out


def finder(frame, near=None):
    """(five points, 106 points, box) of the face nearest `near`, or of the largest; None if that face is not found."""
    from roop import face_util
    found = [f for f in face_util.get_all_faces(frame) or [] if f.landmark_2d_106 is not None]
    if not found:
        return None
    if near is None:
        best = max(found, key=lambda f: np.ptp(np.asarray(f.bbox).reshape(2, 2), 0).prod())
    else:
        best = min(found, key=lambda f: np.linalg.norm(np.asarray(f.kps).mean(0) - near[0].mean(0)))
        if np.linalg.norm(np.asarray(best.kps).mean(0) - near[0].mean(0)) > 0.5 * (near[2][2] - near[2][0]):
            return None                                             # that is somebody else
    return np.asarray(best.kps, float), np.asarray(best.landmark_2d_106, float), np.asarray(best.bbox, float)


def filled(rows):
    """Missing frames filled in between their neighbours, like the app does."""
    known = [i for i, r in enumerate(rows) if r is not None]
    a = np.stack([rows[i].ravel() for i in known])
    return np.column_stack([np.interp(np.arange(len(rows)), known, c) for c in a.T]).reshape(-1, *rows[known[0]].shape)


def errors(kps, truth):
    from roop.face_util import solve_pose_5pt
    eye = np.maximum(np.linalg.norm(truth[:, 1] - truth[:, 0], axis=1), 1.0)
    off = 100 * np.linalg.norm(kps - truth, axis=2).mean(1) / eye
    mouth = 100 * np.linalg.norm(kps[:, 3:] - truth[:, 3:], axis=2).mean(1) / eye
    pose = [np.array([solve_pose_5pt(k) or (np.nan,) * 3 for k in some], float) for some in (kps, truth)]
    turn = np.abs((pose[0] - pose[1] + 180) % 360 - 180)
    out = {}
    for name, v in (("points_pct", off), ("mouth_pct", mouth), ("yaw_deg", turn[:, 0]), ("roll_deg", turn[:, 2])):
        out[name] = {"median": round(float(np.nanmedian(v)), 2), "p95": round(float(np.nanpercentile(v, 95)), 2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--names", default="d1,d2,d5,d6")
    ap.add_argument("--out", default=str(APP.parent / "benchmarks" / "tracking_stage3_points.json"))
    args = ap.parse_args()

    import yaml
    from angle_bench import init_pipeline
    cfg = yaml.safe_load((APP / "config.yaml").read_text(encoding="utf-8"))
    init_pipeline(cfg["provider"], cfg["swap_model"], "None", "None", sync_config=True).processing = True
    from roop import hard_spans as hs, point_tracker as pt, visibility_alignment as va
    from roop.shot_feed import ArrayFeed

    idx, hidden = list(va.POINT_106), np.ones(24)
    hidden[va.LOWER] = 0.0
    clear = [f for f in range(FRAMES) if not C0 <= f < C1]
    stretch, scenes, result = hs.Stretch(0, FRAMES - 1, C0, C1 - 1, tuple(clear)), [], {}
    miss = {"covered": [], "clean": []}
    for name in args.names.split(","):
        cap, clean, frames = cv2.VideoCapture(str(Path(args.clips) / (name + ".mp4"))), [], []
        while len(frames) < FRAMES:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("%s is shorter than %d frames" % (name, FRAMES))
            if max(frame.shape) > 1920:
                frame = cv2.resize(frame, None, fx=0.5, fy=0.5)
            got = finder(frame, clean[-1] if clean else None)
            if got is None:
                raise SystemExit("%s: no face on uncovered frame %d, so no truth" % (name, len(frames)))
            frames.append(frame)
            clean.append(got)
        cap.release()
        truth, dense = np.stack([c[0] for c in clean]), np.stack([c[1] for c in clean])
        quality = {f: float(np.linalg.norm(truth[f, 1] - truth[f, 0]) / np.ptp(clean[f][2][[0, 2]])) for f in clear}
        for kind, colour in COVERS.items():
            shown = [cover(f, truth[i], colour) if C0 <= i < C1 else f for i, f in enumerate(frames)]
            seen = [finder(shown[i], clean[i]) if C0 <= i < C1 else clean[i] for i in range(FRAMES)]
            scenes.append((name, kind, shown, truth, dense, quality,
                           *(filled([None if s is None else s[k] for s in seen]) for k in range(3)),
                           sum(s is None for s in seen)))

    tracks = {}
    for size in (256, 384):
        with pt.TapNextFaceTubeTracker(size=size) as tracker:
            for name, kind, shown, truth, dense, quality, _, _, box, _ in scenes:
                with ArrayFeed(shown, device="cuda") as feed:
                    tracks[name, kind, size] = tracker.track(feed, stretch, dict(enumerate(box)),
                                                             {f: dense[f][idx] for f in clear}, quality)

    part = slice(C0, C1)
    for name, kind, _, truth, dense, _, kps, l106, _, lost in scenes:
        anchors = list(tracks[name, kind, 256].anchors)
        head = va.fit_face_head(dense[anchors][:, idx], truth[anchors])

        def solved(points, visibility):
            out, last = [], None
            for p, v in zip(points, visibility):
                s = va.solve_visibility_weighted_similarity(p, v, head, last)
                last = s if s is not None else last
                out.append(np.full((5, 2), np.nan) if s is None else s.kps)
            return np.array(out)[part]

        row = {"today": errors(kps[part], truth[part]),
               "B": errors(solved(l106[:, idx], np.tile(hidden, (FRAMES, 1))), truth[part])}
        for size in (256, 384):
            t = tracks[name, kind, size]
            row["A_%d" % size] = errors(solved(t.points, t.visibility), truth[part])
        row["head_uncovered"] = errors(solved(dense[:, idx], np.ones((FRAMES, 24))), truth[part])
        row["not_found_frames"] = lost
        row["anchors"] = anchors
        far = hs.lower_face_miss(l106[:, idx], head)
        miss["covered"].append(far[part])
        miss["clean"].append(far[clear])
        row["lower_face_miss"] = {"covered_p10": round(float(np.percentile(far[part], 10)), 3),
                                  "covered_median": round(float(np.median(far[part])), 3),
                                  "clean_p95": round(float(np.percentile(far[clear], 95)), 3)}
        result.setdefault(name, {})[kind] = row

    covered, clean = np.concatenate(miss["covered"]), np.concatenate(miss["clean"])
    limit = float(np.percentile(covered, 10))
    out = {"date": time.strftime("%Y-%m-%d"), "frames": FRAMES, "covered_frames": [C0, C1 - 1], "clips": result,
           "lower_face_limit": {"finds_90_pct": round(limit, 3), "clean_frames_marked": int((clean > limit).sum()),
                                "clean_frames": int(clean.size),
                                "at_current": {"limit": hs.LOWER_FACE_LIMIT,
                                               "found": round(float((covered > hs.LOWER_FACE_LIMIT).mean()), 3),
                                               "clean_marked": int((clean > hs.LOWER_FACE_LIMIT).sum())}}}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for name, kinds in result.items():
        for kind, row in kinds.items():
            print("%s %-5s lost %2d | " % (name, kind, row["not_found_frames"]) + " | ".join(
                "%s pts %.1f/%.1f mouth %.1f yaw %.1f/%.1f roll %.1f/%.1f" % (
                    m, row[m]["points_pct"]["median"], row[m]["points_pct"]["p95"], row[m]["mouth_pct"]["median"],
                    row[m]["yaw_deg"]["median"], row[m]["yaw_deg"]["p95"], row[m]["roll_deg"]["median"],
                    row[m]["roll_deg"]["p95"]) for m in ("today", "B", "A_256", "A_384", "head_uncovered"))
                + " | miss %s" % row["lower_face_miss"])
    print(json.dumps(out["lower_face_limit"]))


if __name__ == "__main__":
    main()
