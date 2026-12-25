"""One real render with the default tracking settings, then the same render resumed: `python tests/verify_tracking_render.py
CLIP OUT [--person 0]`. The clip needs a moment with two faces; the chosen one (from the left) gets their OWN face from
that frame, so nobody is turned into somebody else, and the other one must keep every pixel.

Writes OUT/report.json. Local clips only: `test_stage2_unified_tracking_e2e.py` runs it when ROOP_TRACKING_CLIP is set."""
import argparse
import json
import os
import sys

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [APP, os.path.join(APP, "tests")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--person", type=int, default=0)
    args = ap.parse_args()
    clip, out = os.path.abspath(args.clip), os.path.abspath(args.out)
    os.makedirs(os.path.join(out, "tracks"), exist_ok=True)
    os.chdir(APP)

    import cv2
    import numpy as np
    import angle_bench as ab
    import compare_enhancers_video as compare
    import sample_bench as sb
    import two_face_video as two
    import stage_checkpoint
    from roop import ProcessMgr as pm, foreground_cutout as fc, point_tracker, samurai_sentry
    from roop.face_util import extract_face_images, get_all_faces
    from roop.FaceSet import FaceSet
    from source_gallery import _mask_offsets_from_cfg

    compare.ensure_ffmpeg()
    from settings import Settings
    swapper = Settings("config.yaml").swap_model
    g = ab.init_pipeline("tensorrt", swapper, "None", "None")
    compare.sync_globals_from_config(g)
    g.selected_enhancer, g.swap_model, g.face_swap_mode = "None", swapper, "selected"
    g.execution_threads, g.track_identities, g.temporal_detection = 8, True, True

    _, frame = two.separated_frame_with_fallback(clip)
    target = sorted(get_all_faces(frame), key=lambda f: f.bbox[0])[args.person]
    picture = os.path.join(out, "source.png")
    cv2.imencode(".png", frame)[1].tofile(picture)
    own = min((x[0] for x in extract_face_images(picture, (False, 0))), key=lambda f: abs(f.bbox[0] - target.bbox[0]))
    own.mask_offsets = _mask_offsets_from_cfg()
    source = FaceSet()
    source.faces.append(own)
    source.ref_images.append(frame)

    seen = {}
    composite = pm.ProcessMgr._composite_faces

    def watched(self, pending, plate, painted, bystanders=None):
        before = plate.copy()
        after = composite(self, pending, plate, painted, bystanders)
        moved = np.abs(np.asarray(after, np.float32) - before).max(2)
        touched = 0
        for _, face in pending:
            piece = face.get(fc.CUTOUT)
            if piece is not None:
                x, y, w, h, rows, cols = (int(v) for v in piece[:6])
                cover = samurai_sentry.rle_decode({"size": (rows, cols), "counts": piece[6:]}).astype(np.uint8) * 255
                cover = cv2.resize(cover, (w, h), interpolation=cv2.INTER_LINEAR)[:moved.shape[0] - y, :moved.shape[1] - x] > 127
                touched += int((moved[y:y + h, x:x + w][cover] > 0).sum())
        if pending:
            seen[self._tls.frame_idx] = dict(changed=int((moved > 2).sum()), touched=touched,
                                             cut=any(f.get(fc.CUTOUT) is not None for _, f in pending),
                                             opacity=min(float(f.get("swap_weight", 1.0)) for _, f in pending))
        return after
    pm.ProcessMgr._composite_faces = watched

    def render(name, cache):
        seen.clear()
        g._stage_cache = cache
        options = ab.build_options(g, swapper, "None", stabilize_face=bool(g.CFG.stabilize_face),
                                   stabilize_mask=bool(g.CFG.stabilize_mask))
        path, seconds, _ = sb.run_swap(clip, [source], [target], [0], options, os.path.join(out, name))
        return dict(file=bool(path), seconds=round(seconds, 1), frames={str(k): seen[k] for k in sorted(seen)})

    # the project checkpoint without a project around it: one that saves AND goes on to the swap, then one that reads
    keep = stage_checkpoint.ProjectStageCache
    saving = type("Saving", (stage_checkpoint.SharedTracks,), dict(save_stage1=keep.save_stage1, save_stage2=keep.save_stage2))
    report = {"first": render("first", saving(os.path.join(out, "tracks")))}

    def loaded(*_a, **_k):
        raise SystemExit("a tracking network was loaded again")
    samurai_sentry.SamuraiSentryTracker.__init__ = loaded
    point_tracker.TapNextFaceTubeTracker.__init__ = loaded
    pm.ProcessMgr._precompute_temporal = loaded
    report["again"] = render("again", stage_checkpoint.shared_tracks(f"read:0:{out}/tracks"))
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh)
    sys.stdout.flush()
    os._exit(0)                                          # the TensorRT sessions of a script do not end cleanly


if __name__ == "__main__":
    main()
