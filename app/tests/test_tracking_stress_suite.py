"""Four hard scenes for the tracking, rendered for real with the DEFAULT settings (tracking stage 6).

    A  fast motion and whip-pan blur      a turning, rolling head swept through the picture, smeared by the shutter
    B  a hand and a banana on the mouth   45 to 60 % of the face covered for 90 frames while the head turns
    C  two people meet, overlap, cross    one is swapped, the other must keep every pixel
    D  a cut, and out of the picture      a new shot, then 20 frames without the person

Drawn faces are not found by the detector and real clips have no known answer. So two local clips give the heads and
the scenes move them: every position, angle and covered pixel is known. Nobody gets somebody else's face, each one is
swapped with their OWN.

    ROOP_STRESS_SOLO   one head in front of a plain wall, turning by about 1.5 degrees a frame over the first 45 frames
    ROOP_STRESS_PAIR   two heads side by side; ROOP_STRESS_PAIR_FRAME="300", ROOP_STRESS_PAIR_TURN="1" if upside down
    ROOP_STRESS_3D     1 = the same scenes with geometry_mode 3d_ict_scaffold instead of the default
    ROOP_STRESS_OUT    keep the scenes, the renders and report.json here

Without the clips the real renders are skipped; that the scoring can fail is tested everywhere."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1]
for _p in (str(APP), str(APP / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

W, H, FPS = 1280, 720, 30
FADE = 4                             # frames a swap takes to go or come
SLIVER = 0.03                        # of a face; when less can be seen there is nothing to judge
SCENES = "ABCD"


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


# ── scoring: plain numbers in, plain numbers out ─────────────────────────────────────────────────────────────
def roll_of(kps):
    (x0, y0), (x1, y1) = np.asarray(kps, float)[:2]
    return float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))


def longest_step(values):
    """Largest change between neighbouring frames; frames without a value split the row."""
    steps = np.abs(np.diff(np.asarray(values, float)))
    return float(np.nanmax(steps)) if np.isfinite(steps).any() else 0.0


def score(scene):
    """`scene`: per frame what was true and what the render did (see `render_scene`)."""
    rows = scene["frames"]
    there = np.array([r["there"] for r in rows])
    painted = np.array([r["target"] is not None and r["target"]["changed"] > 0.5 for r in rows])
    # A frame of a fade changes the picture less the better the swap fits it: it has to do its share of what a full one does.
    full = [r["target"]["strength"] for r in rows if r["target"] is not None and r["target"]["opacity"] == 1.0]
    painted |= np.array([r["target"] is not None and 0.0 < r["target"]["opacity"] < 1.0 and bool(full)
                         and r["target"]["strength"] > 0.5 * r["target"]["opacity"] * np.median(full) for r in rows])
    off = there & ~painted & np.array([r["visible"] > SLIVER for r in rows])
    seen = [r["target"] for r in rows]
    roll = np.array([np.nan if s is None or not t else s["roll"] - r["roll"] for r, s, t in zip(rows, seen, there)])
    yaw = np.array([np.nan if s is None or not t else s["yaw"] for s, t in zip(seen, there)])
    true_yaw = np.array([np.nan if r["yaw"] is None else r["yaw"] for r in rows])
    hard = np.array([r["hard"] for r in rows])
    after = np.convolve(hard, np.ones(6), "full")[:len(hard)].astype(bool) & ~hard           # five frames after it
    switches, last = 0, None
    for s in seen:
        if s is not None:
            switches += last is not None and s["track"] != last
            last = s["track"]
    return {
        "frames": len(rows),
        "unswapped_frames": int(off.sum()),
        "flicker_frames": int((off & (np.cumsum(painted) > 0) & (np.cumsum(painted[::-1])[::-1] > 0)).sum()),
        "opacity_below_one": int(sum(s is not None and t and s["opacity"] < 1.0 for s, t in zip(seen, there))),
        "roll_step": longest_step([np.nan if s is None else s["roll"] for s in seen]),
        "yaw_step": longest_step(yaw),
        "roll_error_max": float(np.nanmax(np.abs(roll))) if np.isfinite(roll).any() else None,
        "roll_error_max_hard": float(np.nanmax(np.abs(roll[hard]))) if np.isfinite(roll[hard]).any() else None,
        "yaw_error_max_hard": float(np.nanmax(np.abs((yaw - true_yaw)[hard]))) if np.isfinite((yaw - true_yaw)[hard]).any() else None,
        "snap_back": longest_step(np.where(after | np.roll(after, -1), roll, np.nan)),
        "without_pose": int(sum(s is not None and t and not np.isfinite([s["roll"], s["yaw"]]).all() for s, t in zip(seen, there))),
        "id_switches": switches,
        "bystander_swapped_frames": int(sum(r["bystander_swapped"] for r in rows)),
        "bystander_pixels_changed": int(max((r["bystander_changed"] for r in rows), default=0)),
        "bystander_rim_changed": float(max((r["bystander_rim"] for r in rows), default=0.0)),
        "cover_pixels_changed": float(max((r["cover_changed"] for r in rows), default=0.0)),
        "false_faces": int(sum(r["stray"] > 0 for r in rows)),
    }


def _rows(n=40, **changes):
    row = dict(there=True, hard=False, roll=0.0, yaw=0.0, visible=1.0, bystander_swapped=False, bystander_changed=0,
               bystander_rim=0.0, cover_changed=0.0, stray=0,
               target=dict(changed=1.0, strength=6.0, roll=0.0, yaw=0.0, opacity=1.0, track=1))
    rows = [{**row, "target": dict(row["target"])} for _ in range(n)]
    for f, change in changes.items():
        rows[int(f[1:])].update(change)
    return {"frames": rows}


def test_a_perfect_render_scores_zero():
    told = score(_rows())
    assert all(not told[k] for k in told if k != "frames")


@pytest.mark.parametrize("key, change", [
    ("flicker_frames", dict(target=None)),
    ("flicker_frames", dict(target=dict(changed=0.0, strength=0.0, roll=0, yaw=0, opacity=1.0, track=1))),
    ("flicker_frames", dict(target=dict(changed=0.1, strength=0.4, roll=0, yaw=0, opacity=0.35, track=1))),
    ("opacity_below_one", dict(target=dict(changed=1.0, strength=6.0, roll=0, yaw=0, opacity=0.6, track=1))),
    ("id_switches", dict(target=dict(changed=1.0, strength=6.0, roll=0, yaw=0, opacity=1.0, track=2))),
    ("roll_step", dict(target=dict(changed=1.0, strength=6.0, roll=3.0, yaw=0, opacity=1.0, track=1))),
    ("yaw_step", dict(target=dict(changed=1.0, strength=6.0, roll=0, yaw=9.0, opacity=1.0, track=1))),
    ("roll_error_max", dict(roll=5.0)),
    ("bystander_swapped_frames", dict(bystander_swapped=True)),
    ("bystander_pixels_changed", dict(bystander_changed=7)),
    ("bystander_rim_changed", dict(bystander_rim=0.1)),
    ("cover_pixels_changed", dict(cover_changed=0.1)),
    ("false_faces", dict(there=False, target=None, stray=900)),
    ("without_pose", dict(target=dict(changed=1.0, strength=6.0, roll=0, yaw=float("nan"), opacity=1.0, track=1))),
    ("yaw_error_max_hard", dict(hard=True, yaw=9.0)),
])
def test_every_fault_is_noticed(key, change):
    assert score(_rows(f20=change))[key] > 0


def test_a_face_that_nobody_can_see_need_not_be_swapped():
    assert score(_rows(f20=dict(target=None, visible=0.01)))["unswapped_frames"] == 0
    assert score(_rows(f20=dict(target=None, visible=0.05)))["unswapped_frames"] == 1
    fading = dict(changed=0.4, strength=1.7, roll=0.0, yaw=0.0, opacity=0.35, track=1)
    assert score(_rows(f39=dict(target=fading)))["unswapped_frames"] == 0             # weak because it fades, not because it is gone


def test_a_jump_back_after_a_blur_is_noticed():
    rows = _rows()
    for f in range(10, 20):
        rows["frames"][f]["hard"] = True
        rows["frames"][f]["target"]["roll"] = 6.0
    assert score(rows)["snap_back"] == 6.0                       # wrong on the last blurred frame, right on the next
    for f in range(10, 26):
        rows["frames"][f]["target"]["roll"] = min(6.0, 1.5 * (25 - f))
    assert score(rows)["snap_back"] == 1.5                       # let go slowly


# ── the scenes ───────────────────────────────────────────────────────────────────────────────────────────────
def similarity(angle, scale, centre, to):
    """2x3 that turns by `angle` degrees and scales about `centre`, and puts it at `to`."""
    a = np.radians(angle)
    r = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.hstack([r, (np.asarray(to, float) - r @ np.asarray(centre, float))[:, None]])


def moved(points, m):
    return np.asarray(points, float) @ m[:, :2].T + m[:, 2]


class Solo:
    """The turning head: a picture and its smooth true points for every step of the turn."""

    def __init__(self, clip, find):
        import cv2
        cap = cv2.VideoCapture(clip)
        self.pictures, kps, boxes, self.outlines = [], [], [], []
        for _ in range(45):
            ok, picture = cap.read()
            assert ok, "ROOP_STRESS_SOLO is shorter than 45 frames"
            face = max(find(picture), key=lambda f: f.det_score)
            self.pictures.append(picture)
            kps.append(np.asarray(face.kps, float))
            boxes.append(np.asarray(face.bbox, float))
            self.outlines.append(np.asarray(face.landmark_2d_106, float))
        at = np.arange(45) / 45.0
        # the finder's own trembling is not the truth: a smooth curve through it is
        self.kps = np.stack([np.polyval(np.polyfit(at, np.stack(kps)[:, i, j], 4), at)
                             for i in range(5) for j in range(2)], -1).reshape(-1, 5, 2)
        self.boxes = np.stack([np.polyval(np.polyfit(at, np.stack(boxes)[:, j], 4), at) for j in range(4)], -1)
        self.centre = self.kps.mean((0, 1))

    @staticmethod
    def step(f, last=40):
        """Forth and back between steps 5 and `last`, one a frame, with a short rest at both ends."""
        n = last - 5
        k = f % (2 * n + 8)
        return 5 + (k if k <= n else n if k <= n + 4 else 2 * n + 4 - k if k <= 2 * n + 4 else 0)

    def shot(self, f, m, last=40):
        import cv2
        i = self.step(f, last)
        return cv2.warpAffine(self.pictures[i], m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def motion(f):
    """Where the head of scene A is: sweeps of up to 47 pixels and 1.3 degrees a frame."""
    return (W / 2 + 290 * np.sin(2 * np.pi * f / 39), H / 2 + 45 * np.sin(2 * np.pi * f / 53),
            24 * np.sin(2 * np.pi * f / 115))


LAST = 36                       # beyond this step the head itself turns by more than the 2 degrees a frame of scene A
BURSTS = ((14, 14), (44, 18), (78, 20))                          # first frame and length; the shutter opens and closes


def scene_a(solo):
    import cv2
    for f in range(120):
        burst = next((b for b in BURSTS if b[0] <= f < b[0] + b[1]), None)
        shutter = 0.3 + (2.0 * np.sin(np.pi * (f - burst[0] + 1) / (burst[1] + 1)) if burst else 0.0)
        total, mid = np.zeros((H, W, 3), np.float32), None
        for t in np.linspace(-0.5, 0.5, 25 if burst else 5):
            x, y, roll = motion(f + t * shutter)
            cv2.accumulate(solo.shot(f, similarity(roll, 0.62, solo.centre, (x, y)), LAST), total)
        x, y, roll = motion(f)
        mid = similarity(roll, 0.62, solo.centre, (x, y))
        yield dict(picture=(total / (25 if burst else 5)).astype(np.uint8), kps=moved(solo.kps[solo.step(f, LAST)], mid),
                   outline=moved(solo.outlines[solo.step(f, LAST)], mid), hard=burst is not None)


def hand_and_banana(size, seed=4):
    """(picture, alpha) of `size` = (width, height): a palm with four fingers over a banana. Drawn; only faces have to be real."""
    import cv2
    w, h = size
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    shade = 0.82 + 0.18 * np.sin(np.pi * x / w)
    picture = np.stack([96 * shade, 128 * shade, 186 * shade], -1)
    fingers = np.abs(((x / w * 4) % 1.0) - 0.5)                                 # dark lines between the fingers
    picture *= (1.0 - 0.45 * np.clip((fingers - 0.44) / 0.06, 0, 1) * (y < 0.6 * h))[..., None]
    middle = h * (0.42 + 0.16 * ((x / w - 0.5) * 2) ** 2)
    across = np.abs(y - middle) / (0.17 * h)
    banana = np.stack([40 + 0 * x, 205 - 45 * across, 238 - 40 * across], -1)
    picture = np.where((across < 1.0)[..., None], banana, picture)
    picture += cv2.GaussianBlur(rng.normal(0, 14, (h, w, 3)).astype(np.float32), (0, 0), 1.2)
    alpha = np.zeros((h, w), np.float32)
    r = int(0.16 * h)
    cv2.rectangle(alpha, (r, 2), (w - r, h - 3), 1.0, -1)
    cv2.rectangle(alpha, (2, r), (w - 3, h - r), 1.0, -1)
    for cx in (r + 1, w - r - 2):
        for cy in (r + 2, h - r - 3):
            cv2.circle(alpha, (cx, cy), r, 1.0, -1)
    return np.clip(picture, 0, 255).astype(np.float32), cv2.GaussianBlur(alpha, (0, 0), 1.2)


def put(picture, sprite, m):
    """`sprite` = (picture, alpha) laid over `picture`; returns the full-size alpha."""
    import cv2
    alpha = cv2.warpAffine(sprite[1], m, (W, H), flags=cv2.INTER_LINEAR)
    colour = cv2.warpAffine(sprite[0], m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    picture[:] = np.clip(alpha[..., None] * colour + (1.0 - alpha[..., None]) * picture, 0, 255).astype(np.uint8)
    return alpha


COVERED = range(30, 120)


def scene_b(solo):
    size = (int(1.25 * 0.75 * (solo.boxes[20][2] - solo.boxes[20][0])), int(0.75 * (solo.boxes[20][3] - solo.boxes[20][1])))
    thing = hand_and_banana(size)
    for f in range(150):
        m = similarity(16 * np.sin(2 * np.pi * f / 100), 0.75, solo.centre,
                       (W / 2 + 40 * np.sin(2 * np.pi * f / 90), H / 2))
        i = solo.step(f)
        picture, cover = solo.shot(f, m), None
        x0, y0, x1, y1 = solo.boxes[i]
        share = 0.525 + 0.075 * np.sin(2 * np.pi * (f - COVERED[0]) / 45)      # 45 to 60 % of the height of the face
        late = max(COVERED[0] - f, f - COVERED[-1], 0)                         # comes from below in eight frames
        if late <= 8:
            top = np.array([(x0 + x1) / 2, y1 - share * (y1 - y0)])
            tilt = 16 * np.sin(2 * np.pi * f / 100) + 7 * np.sin(2 * np.pi * f / 37)
            cover = put(picture, thing, similarity(tilt, 1.0, (size[0] / 2, 0), moved(top[None], m)[0] + (0, late * 48)))
        yield dict(picture=picture, kps=moved(solo.kps[i], m), outline=moved(solo.outlines[i], m), hard=f in COVERED,
                    cover=None if cover is None else cover > 0.99)


class Pair:
    """Two heads cut out of one picture they are both in."""

    def __init__(self, clip, find, number, turned):
        import cv2
        cap = cv2.VideoCapture(clip)
        cap.set(cv2.CAP_PROP_POS_FRAMES, number)
        ok, picture = cap.read()
        assert ok, "ROOP_STRESS_PAIR_FRAME is past the end"
        picture = picture[::-1, ::-1].copy() if turned else picture
        faces = sorted(find(picture), key=lambda f: f.bbox[0])
        assert len(faces) == 2, "ROOP_STRESS_PAIR needs exactly two faces on that frame"
        self.heads = []
        for face in faces:
            x0, y0, x1, y1 = (float(v) for v in face.bbox)
            w, h, c = x1 - x0, y1 - y0, ((x0 + x1) / 2, (y0 + y1) / 2 - 0.10 * (y1 - y0))
            alpha = np.zeros(picture.shape[:2], np.float32)
            cv2.ellipse(alpha, (int(c[0]), int(c[1])), (int(0.72 * w), int(0.72 * h)), 0, 0, 360, 1.0, -1)
            self.heads.append(dict(sprite=(picture.astype(np.float32), cv2.GaussianBlur(alpha, (0, 0), 2.0)), kps=np.asarray(face.kps, float),
                                   box=np.array([x0, y0, x1, y1]), outline=np.asarray(face.landmark_2d_106, float),
                                    centre=((x0 + x1) / 2, (y0 + y1) / 2)))
        self.scale = [260.0 / (h["box"][3] - h["box"][1]) for h in self.heads]
        noise = np.random.default_rng(0).integers(70, 120, (H // 40, W // 40, 3), np.uint8)
        self.wall = cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC)


def box_iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def scene_c(pair):
    """The left person is swapped. The other one comes in front, stays there, goes, and then crosses to the other side."""
    def glide(f, a, b):
        t = min(max((f - a) / (b - a), 0.0), 1.0)
        return t * t * (3 - 2 * t)
    for f in range(170):
        gap = 480 - 470 * glide(f, 5, 40) + 470 * glide(f, 70, 95) - 960 * glide(f, 100, 160)
        ax, ay = 480 + 25 * np.sin(2 * np.pi * f / 60), 370
        bx, by = ax + gap, ay - 96 + 8 * np.sin(2 * np.pi * f / 45)
        picture, out = pair.wall.copy(), []
        for head, scale, (x, y), turn in zip(pair.heads, pair.scale, ((ax, ay), (bx, by)), (5, -6)):
            m = similarity(turn * np.sin(2 * np.pi * f / 70), scale, head["centre"], (x, y))
            alpha = put(picture, head["sprite"], m)
            x0, y0, x1, y1 = head["box"]
            corners = moved([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], m)
            out.append(dict(alpha=alpha, kps=moved(head["kps"], m), outline=moved(head["outline"], m),
                            box=(*corners.min(0), *corners.max(0))))
        yield dict(picture=picture, kps=out[0]["kps"], outline=out[0]["outline"], hard=box_iou(out[0]["box"], out[1]["box"]) > 0.05,
                   iou=box_iou(out[0]["box"], out[1]["box"]), cover=out[1]["alpha"] > 0.01, bystander=out[1]["alpha"] > 0.99,
                   bystander_kps=out[1]["kps"], bystander_outline=out[1]["outline"])


CUT, AWAY = 50, range(100, 120)


def scene_d(solo):
    """A cut at frame 50; then out of the picture to the right, 20 frames nobody, and in again on the left."""
    for f in range(170):
        if f < CUT:
            m = similarity(-6, 0.55, solo.centre, (380 + 2 * f, 330))
        else:
            half = 0.7 * (solo.boxes[20][2] - solo.boxes[20][0]) * 0.75
            x = 700.0
            if f > 85:
                x += (W + half + 60 - x) * ((f - 85) / (AWAY[0] - 85)) ** 2
            if f in AWAY:
                x = W + 5000.0
            if f > AWAY[-1]:
                left = max(1.0 - (f - AWAY[-1]) / 16.0, 0.0)
                x = 560.0 - (560.0 + half + 60) * left ** 2
            m = similarity(8 * np.sin(2 * np.pi * f / 90), 0.75, solo.centre, (x, 380))
        picture = solo.shot(f, m)
        if f >= CUT:                                             # another place: warmer and with a pattern on the wall
            stripes = 10 * np.sin(np.arange(H) / 9.0)[:, None, None]
            wall = np.abs(picture.astype(int) - picture[5, 5]).max(2, keepdims=True) < 12
            picture = np.clip(picture * np.array([0.8, 0.95, 1.1]) + stripes * wall, 0, 255).astype(np.uint8)
        kps = moved(solo.kps[solo.step(f)], m)
        yield dict(picture=picture, kps=kps, outline=moved(solo.outlines[solo.step(f)], m), hard=False, there=bool(kps[:, 0].min() > 0 and kps[:, 0].max() < W))


# ── one render with nothing set ──────────────────────────────────────────────────────────────────────────────
def main(out, wanted):
    import shutil
    import tempfile
    import yaml
    import settings
    from roop import tracking_config
    os.chdir(APP)
    for name in tracking_config.ENV.values():
        os.environ.pop(name, None)
    plain, fresh = settings.Settings, os.path.join(tempfile.mkdtemp(prefix="stress_"), "config.yaml")
    shutil.copy("default_config.yaml", fresh)                    # what the installer does
    settings.Settings = lambda _path, **more: plain(fresh, **more)
    with open(fresh, encoding="utf-8") as fh:
        settings.apply_env(yaml.safe_load(fh), os.environ)       # and what run.py does on the very first start: the file as it is
    if os.environ.get("ROOP_STRESS_3D") == "1":
        os.environ[tracking_config.ENV["geometry_mode"]] = tracking_config.SCAFFOLD
        assert tracking_config.geometry(), "tools/pack_ict_facekit.py makes the head file"
    first_start = set(os.environ)
    import cv2
    import angle_bench as ab
    import compare_enhancers_video as compare
    import sample_bench as sb
    from api import map_mask_engine
    from synthetic_scenes import write_clip
    from roop import ProcessMgr as pm, trajectory_cache
    from roop.face_util import extract_face_images, get_all_faces, solve_pose_5pt
    from roop.FaceSet import FaceSet
    from source_gallery import _mask_offsets_from_cfg

    compare.ensure_ffmpeg()
    cfg = settings.Settings("")
    mask = map_mask_engine(cfg.mask_engine, "")
    g = ab.init_pipeline(cfg.provider, cfg.swap_model, cfg.selected_enhancer, mask)
    compare.sync_globals_from_config(g, verbose=False)
    for name in [n for n in os.environ if n.startswith("ROOP_") and n not in first_start]:
        del os.environ[name]                                     # the benches fill in what the new file does not name
    g.selected_enhancer, g.swap_model, g.face_swap_mode = cfg.selected_enhancer, cfg.swap_model, "selected"
    g.execution_threads, g.track_identities, g.temporal_detection = int(cfg.max_threads), bool(cfg.track_identities), bool(cfg.temporal_detection)
    # what a render started from the app sets and the benches do not (api.py, render_policy.py)
    g.sparse_auto_range, g.mask_flow_warp = True, bool(cfg.mask_flow_warp)

    def find(picture):
        return get_all_faces(picture) or []
    solo = Solo(os.environ["ROOP_STRESS_SOLO"], find) if set(wanted) & set("ABD") else None
    pair = Pair(os.environ["ROOP_STRESS_PAIR"], find, int(os.environ.get("ROOP_STRESS_PAIR_FRAME", 0)),
                os.environ.get("ROOP_STRESS_PAIR_TURN") == "1") if "C" in wanted else None
    known, seen, composite = [], {}, pm.ProcessMgr._composite_faces

    def watched(self, pending, plate, painted, bystanders=None):
        before = plate.copy()
        after = composite(self, pending, plate, painted, bystanders)
        f = getattr(self._tls, "frame_idx", None)
        if f is not None and f < len(known) and not getattr(self, "is_preview", False):
            change = np.abs(np.asarray(after, np.float32) - before).max(2)
            seen[f] = (change, [dict(kps=np.array(face["kps"], float), opacity=float(face.get("swap_weight", 1.0)),
                                     track=int(face.get("_track_id", -1))) for _, face in pending])
        return after
    pm.ProcessMgr._composite_faces = watched

    report = {"settings": {k: getattr(cfg, k, None) for k in ("provider", "swap_model", "selected_enhancer", "mask_engine")},
              "threads": g.execution_threads,
              "tracking": tracking_config.values(), "scenes": {}}
    for name in wanted:
        known[:] = list({"A": scene_a, "B": scene_b, "D": scene_d}[name](solo) if name != "C" else scene_c(pair))
        clip = write_clip([k["picture"] for k in known], os.path.join(out, f"scene_{name}.mp4"))
        first = known[0]["picture"]
        still = os.path.join(out, f"face_{name}.png")
        cv2.imencode(".png", first)[1].tofile(still)

        def nearest(faces, box=lambda f: f.kps):
            return min(faces, key=lambda f: np.abs(np.asarray(box(f), float) - known[0]["kps"]).max())
        own = nearest([x[0] for x in extract_face_images(still, (False, 0))])
        own.mask_offsets = _mask_offsets_from_cfg()
        source = FaceSet()
        source.faces.append(own)
        source.ref_images.append(first)
        seen.clear()
        options = ab.build_options(g, cfg.swap_model, mask, stabilize_face=bool(cfg.stabilize_face),
                                   stabilize_mask=bool(cfg.stabilize_mask),
                                   stabilize_mask_strength=float(cfg.stabilize_mask_strength), stabilize_enhancer=bool(cfg.stabilize_enhancer))
        path, seconds, _ = sb.run_swap(clip, [source], [nearest(find(first))], [0], options, os.path.join(out, name))
        cache = trajectory_cache.active()
        rows = []
        for f, true in enumerate(known):
            change, faces = seen.get(f, (np.zeros((H, W), np.float32), []))
            eyes = np.linalg.norm(true["kps"][1] - true["kps"][0])
            target = min(faces, key=lambda x: np.abs(x["kps"] - true["kps"]).mean(), default=None)
            if target is not None and np.abs(target["kps"] - true["kps"]).mean() > 0.6 * eyes:
                target = None
            inside, theirs = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(inside, cv2.convexHull(true["outline"].round().astype(np.int32)), 1)
            if true.get("bystander") is not None:
                cv2.fillConvexPoly(theirs, cv2.convexHull(true["bystander_outline"].round().astype(np.int32)), 1)
            cover, body = true.get("cover"), true.get("bystander")
            visible = (inside > 0) & (~cover if cover is not None else True)
            told = None
            if target is not None:
                pose = solve_pose_5pt(target["kps"].astype(np.float32)) or (np.nan,) * 3
                told = dict(changed=float((change[visible] > 1).mean()) if visible.any() else 0.0,
                            strength=float(change[visible].mean()) if visible.any() else 0.0, roll=roll_of(target["kps"]),
                            yaw=float(pose[0]), opacity=target["opacity"], track=target["track"],
                            off=float(np.linalg.norm(target["kps"] - true["kps"], axis=1).mean() / eyes))
            pose = solve_pose_5pt(true["kps"].astype(np.float32))
            near = true.get("bystander_kps")
            rows.append(dict(there=true.get("there", True), hard=true["hard"], roll=roll_of(true["kps"]), yaw=float(pose[0]) if pose else None,
                             visible=float(visible.sum() / max(inside.sum(), 1)), iou=true.get("iou"), target=told,
                             bystander_swapped=bool(near is not None and any(
                                 np.abs(x["kps"] - near).mean() < 0.3 * eyes and x is not target for x in faces)),
                             bystander_changed=int((change[body & (theirs > 0)] > 0).sum()) if body is not None else 0,
                             stray=0 if inside.any() else int((change > 1).sum()),       # paint where nobody is
                             bystander_rim=float((change[body] > 0).mean()) if body is not None else 0.0,
                             cover_changed=float((change[cover] > 12).mean()) if cover is not None and body is None and cover.any() else 0.0))
        print(f"[Stress] {name}", score({"frames": rows}), flush=True)
        report["scenes"][name] = dict(file=path, clip=clip, seconds=round(seconds, 1), frames=rows,
                                      tracking=(cache.meta.get("tracking") if cache is not None else None))
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, default=lambda v: v.item())
    sys.stdout.flush()
    os._exit(0)                                                  # the TensorRT sessions of a script do not end cleanly


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    missing = [n for n in ("ROOP_STRESS_SOLO", "ROOP_STRESS_PAIR") if not os.path.isfile(os.environ.get(n, ""))]
    if missing:
        pytest.skip("local clips needed: " + ", ".join(missing))
    out = Path(os.environ.get("ROOP_STRESS_OUT") or tmp_path_factory.mktemp("stress"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").unlink(missing_ok=True)
    done = subprocess.run([sys.executable, __file__, str(out), SCENES], cwd=APP, timeout=1500, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    (out / "render.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    assert (out / "report.json").is_file(), done.stdout[-3000:] + done.stderr[-3000:]
    return json.loads((out / "report.json").read_text(encoding="utf-8"))["scenes"]


@pytest.mark.gpu
def test_a_fast_motion_and_whip_pan_blur(rendered):
    told = score(rendered["A"])
    assert told["flicker_frames"] == told["unswapped_frames"] == told["opacity_below_one"] == 0, told
    assert told["roll_step"] <= 2.0 and told["yaw_step"] <= 2.0, told
    assert told["snap_back"] <= 2.0 and told["id_switches"] == told["without_pose"] == 0, told
    # a face that never turns takes no steps either
    assert told["roll_error_max"] <= 4.0 and told["yaw_error_max_hard"] <= 4.0, told


@pytest.mark.gpu
def test_b_a_hand_and_a_banana_on_the_mouth(rendered):
    told = score(rendered["B"])
    assert told["flicker_frames"] == told["unswapped_frames"] == told["opacity_below_one"] == 0, told
    assert told["roll_error_max_hard"] <= 1.8, told
    assert told["cover_pixels_changed"] <= 0.01, told
    assert told["id_switches"] == told["without_pose"] == 0


@pytest.mark.gpu
def test_c_two_people_meet_overlap_and_cross(rendered):
    told = score(rendered["C"])
    assert 0.40 <= max(r["iou"] for r in rendered["C"]["frames"]) <= 0.55
    assert told["id_switches"] == 0 and told["flicker_frames"] == told["unswapped_frames"] == told["opacity_below_one"] == 0, told
    assert told["bystander_swapped_frames"] == 0 and told["bystander_pixels_changed"] == 0, told


@pytest.mark.gpu
def test_d_a_cut_and_out_of_the_picture(rendered):
    rows, told = rendered["D"]["frames"], score(rendered["D"])
    assert told["false_faces"] == told["unswapped_frames"] == told["without_pose"] == 0, told
    level = [0.0 if r["target"] is None else r["target"]["opacity"] for r in rows]
    assert min(level[:86]) == 1.0                                # full on both sides of the cut
    assert longest_step([r["target"]["roll"] - r["roll"] for r in rows[CUT - 5:CUT + 5]]) <= 2.0
    gone = level.index(0.0)
    back = next(f for f in range(gone, len(level)) if level[f] > 0)
    returned = next(f for f in range(AWAY[0], len(rows)) if rows[f]["there"])
    assert AWAY[0] - 3 <= gone <= AWAY[0] and back <= returned + 1
    assert [0 < v < 1 for v in level[gone - FADE - 1:gone]] == [False] + [True] * FADE
    assert [0 < v < 1 for v in level[back:back + FADE + 1]] == [True] * FADE + [False]
    assert min(level[back + FADE:]) == 1.0 and longest_step(level) < 0.5
    # and what is painted fades, not only the number that says so
    full = np.median([rows[f]["target"]["strength"] for f in (*range(gone - 12, gone - 5), *range(back + 5, back + 12))])
    for f in (*range(gone - FADE, gone), *range(back, back + FADE)):
        assert abs(rows[f]["target"]["strength"] / full - level[f]) < 0.35, (f, rows[f]["target"], full)


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else SCENES)
