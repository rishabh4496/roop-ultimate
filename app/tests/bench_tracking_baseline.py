"""Baseline of the CURRENT face-tracking pre-pass (Stage 2), for the tracking stages to be compared against.

    app/env/Scripts/python.exe app/tests/bench_tracking_baseline.py [--out FILE] [--repeats 3]

It drives `ProcessMgr._precompute_temporal`, the pass every render runs, with the detector and settings of
`app/config.yaml`. It does NOT touch `optimized_prepass.FacePrepass`: no render imports that one.

Scenes are made from two local faceset photos moved over a seeded background (`synthetic_scenes.py`; drawn faces are not
detected), so the true position of each person is known in every frame:

  motion_blur   one person sweeping left and right; bursts of frames smeared along the motion
  lower_face    one person drifting slowly; a skin-toned block covers all below the eyes, 4 to 24 frames
  crossing      two people passing each other again and again, front person and overlap changing every pass

Per person and frame the plan either holds a face near the true position or it does not:

  missed_by_detector   no real detection there (gap filling may still have covered it)
  dropout_frames       nothing in the plan: the swap would be off on this frame. In `crossing` this includes frames
                       where the person is hidden behind the other, which is correct; `_hard` counts the overlap frames
  flicker_count        separate off periods between two frames that are on
  ghost_faces          faces in the plan where nobody is: a lost track that drifts on
  false_cuts           scene cuts found; no clip here has one, and every cut ends all tracks
  id_switches          the track number of a person changed; id_swaps: it became the other person's number

Speed is measured on 600 frames of the crossing scene, first run discarded, the others being the null control.
Photos: ROOP_TEST_FACESETS="a,b", else the first two in app/facesets. Names are never written to the result.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
ROOT = os.path.dirname(APP)
for _p in (APP, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SCENE_FRAMES = 240
SPEED_FRAMES = 600
MATCH_RADIUS = 0.35          # of the sprite edge; nearest pairs are matched first
OCCLUSIONS = ((30, 4), (60, 8), (95, 12), (135, 16), (185, 24))         # (first frame, length)
BLURS = ((25, 3, 40), (60, 5, 70), (100, 8, 100), (145, 12, 130), (195, 16, 160))    # (first, length, smear px)


def pick_facesets():
    names = [n for n in os.environ.get("ROOP_TEST_FACESETS", "").split(",") if n][:2]
    folder = os.path.join(APP, "facesets")
    if not names and os.path.isdir(folder):
        names = sorted(f[:-4] for f in os.listdir(folder) if f.endswith(".png"))[:2]
    if len(names) < 2:
        raise SystemExit("two faceset photos are needed: set ROOP_TEST_FACESETS=\"a,b\"")
    digests = []
    for name in names:
        with open(os.path.join(folder, name + ".png"), "rb") as fh:
            digests.append(hashlib.sha256(fh.read()).hexdigest()[:8])
    return names, digests


def bursts(spans, frame):
    return next((span for span in spans if span[0] <= frame < span[0] + span[1]), None)


def motion_blur(sc, photo):
    import numpy as np
    im, alpha = photo
    frames, truth, hard = [], [], []
    for k in range(SCENE_FRAMES):
        cx = sc.W / 2 + 260 * np.sin(2 * np.pi * k / 80)
        burst = bursts(BLURS, k)
        # The smear grows and fades over the burst: an instant one is unlike any camera.
        smear = burst[2] * np.sin(np.pi * (k - burst[0] + 1) / (burst[1] + 1)) if burst else 0.0
        steps = np.linspace(-0.5, 0.5, 17) * smear if burst else [0.0]
        total = np.zeros((sc.H, sc.W, 3), np.float32)
        for offset in steps:                                    # an open shutter: the average over the path
            frame = sc.background()
            sc.paste(frame, im, alpha, cx + offset, sc.H / 2)
            total += frame
        frames.append((total / len(steps)).astype(np.uint8))
        truth.append([(cx, sc.H / 2)])
        hard.append(burst is not None)
    return frames, truth, hard


def lower_face(sc, photo):
    import numpy as np
    im, alpha = photo
    frames, truth, hard = [], [], []
    for k in range(SCENE_FRAMES):
        cx, cy = sc.W / 2 + 60 * np.sin(2 * np.pi * k / 120), sc.H / 2
        frame = sc.background()
        sc.paste(frame, im, alpha, cx, cy)
        burst = bursts(OCCLUSIONS, k)
        if burst:
            half, noise = sc.SIZE // 2, np.random.default_rng(k)
            y0, y1, x0, x1 = int(cy), int(cy) + half + 10, int(cx) - half, int(cx) + half
            skin = np.array([120, 150, 205], np.float32) + noise.normal(0, 5, (y1 - y0, x1 - x0, 3))
            frame[y0:y1, x0:x1] = np.clip(skin, 0, 255).astype(np.uint8)
        frames.append(frame)
        truth.append([(cx, cy)])
        hard.append(burst is not None)
    return frames, truth, hard


def crossing(sc, photos, count):
    """Passes of 60 frames. Vertical offset sets the overlap: at 0.1 of the edge the front person hides the other."""
    import numpy as np
    frames, truth, hard = [], [], []
    for k in range(count):
        which, phase = divmod(k, 60)
        dy = sc.SIZE * (0.4, 0.1, 0.6, 0.2)[which % 4]
        dx = 230 * np.cos(np.pi * phase / 59) * (1 if which % 2 == 0 else -1)
        centres = [(sc.W / 2 - dx, sc.H / 2 - dy / 2), (sc.W / 2 + dx, sc.H / 2 + dy / 2)]
        frame = sc.background()
        for person in ((0, 1) if which % 4 in (0, 3) else (1, 0)):       # drawn last = in front
            sc.paste(frame, *photos[person], *centres[person])
        frames.append(frame)
        truth.append(centres)
        hard.append(sc.sprite_iou(*centres) > 0)
    return frames, truth, hard


def score(plan, truth, hard, edge):
    """Compare a {frame: [Face]} plan with the known centres. Pure: `test_tracking_stage0.py` checks it."""
    import numpy as np
    people = len(truth[0])
    out = {"frames": len(truth), "people": people, "hard_frames": int(sum(hard)), "missed_by_detector": 0,
           "dropout_frames": 0, "dropout_frames_hard": 0, "flicker_count": 0, "ghost_faces": 0, "id_switches": 0, "id_swaps": 0}
    last_id, owner = [None] * people, {}
    on = np.zeros((people, len(truth)), bool)
    for k, centres in enumerate(truth):
        faces = [(((f["bbox"][0] + f["bbox"][2]) / 2, (f["bbox"][1] + f["bbox"][3]) / 2), f) for f in plan.get(k, ())]
        pairs = sorted((float(np.hypot(c[0] - x, c[1] - y)), p, i) for p, (x, y) in enumerate(centres)
                       for i, (c, _) in enumerate(faces))
        taken_p, taken_f = {}, set()
        for distance, p, i in pairs:
            if distance <= MATCH_RADIUS * edge and p not in taken_p and i not in taken_f:
                taken_p[p] = faces[i][1]
                taken_f.add(i)
        out["ghost_faces"] += sum(1 for i, (c, _) in enumerate(faces) if i not in taken_f and all(
            np.hypot(c[0] - x, c[1] - y) > MATCH_RADIUS * edge for x, y in centres))
        for p in range(people):
            face = taken_p.get(p)
            if face is None or face.get("_interpolated") or face.get("_coasted"):
                out["missed_by_detector"] += 1
            if face is None:
                out["dropout_frames"] += 1
                out["dropout_frames_hard"] += int(hard[k])
                continue
            on[p, k] = True
            track = face.get("_track_id")
            if last_id[p] is not None and track != last_id[p]:
                out["id_switches"] += 1
                out["id_swaps"] += int(owner.get(track, p) != p)
            last_id[p] = track
            owner[track] = p
    for row in on:
        seen = np.flatnonzero(row)
        out["flicker_count"] += int(np.count_nonzero(np.diff(seen) > 1)) if len(seen) else 0
    return out


class DeviceMemory(threading.Thread):
    """Highest memory use of the whole GPU, sampled every 20 ms (Windows reports no per-process figure)."""

    def __init__(self):
        super().__init__(daemon=True)
        import pynvml
        pynvml.nvmlInit()
        self._read = lambda h=pynvml.nvmlDeviceGetHandleByIndex(0): pynvml.nvmlDeviceGetMemoryInfo(h).used / 2 ** 20
        self.idle = self.peak = self._read()
        self._halt = threading.Event()

    def run(self):
        while not self._halt.wait(0.02):
            self.peak = max(self.peak, self._read())

    def stop(self):
        self._halt.set()
        self.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=os.path.join(ROOT, "benchmarks", "tracking_stage0_baseline.json"))
    parser.add_argument("--repeats", type=int, default=3, help="speed runs after the discarded warm-up run")
    args = parser.parse_args()
    out_path = os.path.abspath(args.out)
    names, digests = pick_facesets()
    os.environ["ROOP_TEST_FACESETS"] = ",".join((*names, names[0]))      # synthetic_scenes reads three at import

    memory = DeviceMemory()
    memory.start()
    import synthetic_scenes as sc
    from angle_bench import init_pipeline
    from probe_prepass_stage11 import make_mgr
    import yaml
    with open(os.path.join(APP, "config.yaml"), encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    g = init_pipeline(config["provider"], config["swap_model"], "None", "None", sync_config=True)
    g.execution_threads = 20
    g.processing = True

    photos = [sc.sprite(name) for name in names]
    scenes = {"motion_blur": motion_blur(sc, photos[0]), "lower_face": lower_face(sc, photos[0]),
              "crossing": crossing(sc, photos, SCENE_FRAMES)}

    def prepass(path, count):
        mgr = make_mgr()
        started = time.perf_counter()
        mgr._precompute_temporal(path, None, 0, count, count)
        return time.perf_counter() - started, mgr._temporal_faces or {}, len(getattr(mgr, "_shot_boundaries", None) or ())

    results, fps = {}, []
    with tempfile.TemporaryDirectory(prefix="tracking_stage0_") as folder:
        for name, (frames, truth, hard) in scenes.items():
            clip = sc.write_clip(frames, os.path.join(folder, name + ".mp4"))
            _, plan, cuts = prepass(clip, len(frames))
            results[name] = {**score(plan, truth, hard, sc.SIZE), "false_cuts": cuts}
            clear = (results[name]["frames"] - results[name]["hard_frames"]) * results[name]["people"]
            misses = results[name]["dropout_frames"] - results[name]["dropout_frames_hard"]
            if misses > 0.1 * clear:         # the detector is off, blocked or on the wrong photo: no baseline
                raise SystemExit("%s: %d of %d unobstructed faces have no track; nothing written" % (name, misses, clear))
        clip = sc.write_clip(crossing(sc, photos, SPEED_FRAMES)[0], os.path.join(folder, "speed.mp4"))
        for run in range(args.repeats + 1):
            seconds, plan, _ = prepass(clip, SPEED_FRAMES)
            if len(plan) < 0.9 * SPEED_FRAMES:
                raise SystemExit("speed run found faces on %d of %d frames; nothing written" % (len(plan), SPEED_FRAMES))
            if run:
                fps.append(round(SPEED_FRAMES / seconds, 2))
    memory.stop()

    import torch
    report = {
        "schema": 1,
        "measured": "ProcessMgr._precompute_temporal",
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "settings": {key: config.get(key) for key in (
            "provider", "trt_precision", "detector_engine", "face_detector_size", "face_detector_threshold",
            "prepass_detect_interval", "prepass_landmark_filter", "temporal_step")},
        "photos_sha256_8": digests,
        "frame_size": [sc.W, sc.H],
        "speed": {"frames": SPEED_FRAMES, "fps_runs": fps, "fps_median": sorted(fps)[len(fps) // 2]},
        "vram_mb": {"idle": round(memory.idle), "peak": round(memory.peak), "added": round(memory.peak - memory.idle),
                    "scope": "whole GPU"},
        "scenes": results,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
