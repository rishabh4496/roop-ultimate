"""Render one certification arm through the production batch entry point."""

import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time


APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP / "tests"), str(APP)]


def main():
    import fixtures
    from roop.render_policy import TOP_LEVEL_PRESETS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", required=True, choices=(*TOP_LEVEL_PRESETS, "installed"))
    parser.add_argument("--video", default="double/d4.mp4")
    parser.add_argument("--source", default="ashna", help="Library faceset name")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--frames", required=True, type=int)
    parser.add_argument("--threads", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.frames <= 0 or args.threads <= 0:
        parser.error("--frames and --threads must be positive")
    video = str(Path(fixtures.clip(args.video, required=True)).resolve())
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    from two_face_video import _apply_startup_runtime_environment, ensure_ffmpeg, load_library_faceset
    import angle_bench
    import psutil
    from telemetry import _smi, cpu_topology, sample_loop

    ensure_ffmpeg()
    _apply_startup_runtime_environment()
    from roop import stage_telemetry as telemetry
    from roop import core
    from roop.benchmark.regression import probe
    from roop.ProcessEntry import ProcessEntry
    from settings import Settings
    from api import map_mask_engines

    cfg = Settings(str(APP / "config.yaml"))
    patch = TOP_LEVEL_PRESETS[args.preset]["patch"] if args.preset != "installed" else {}
    swapper = patch.get("swap_model", cfg.swap_model)
    enhancer = patch.get("selected_enhancer", cfg.selected_enhancer)
    mask = patch.get("mask_engine", cfg.mask_engine)
    masks = map_mask_engines(mask, cfg.mask_engine_2, cfg.mask_clip_text)
    g = angle_bench.init_pipeline(args.provider, swapper, enhancer, mask, sync_config=True,
                                 swap_model_mask_strength=cfg.swap_model_mask_strength)
    for key, value in patch.items():
        setattr(g, key, value)
        setattr(g.CFG, key, value)
    g.refine_landmarks = patch.get("refine_landmarks", cfg.refine_landmarks)
    g.detector_engine = cfg.detector_engine
    g.subsample_size = int(patch.get("subsample_upscale", cfg.subsample_upscale).removesuffix("px"))
    g.execution_threads = args.threads
    g.face_swap_mode = "all"
    g.sparse_auto_range = True
    g.output_path = str(out)
    g.INPUT_FACESETS = [load_library_faceset(args.source)]
    g.TARGET_FACES, g.TARGET_FACE_GROUP = [], []
    work = {"preset": args.preset, "patch": patch, "video": video, "provider": args.provider,
            "detector": g.detector_engine, "mask": mask, "swapper": swapper, "enhancer": enhancer,
            "crop_size": g.subsample_size, "threads": args.threads, "frames": args.frames}
    print(json.dumps(work), flush=True)
    _, _, fps, frame_count = probe(video)
    if args.frames > frame_count:
        parser.error(f"requested {args.frames} frames from a {frame_count}-frame video")
    entry = ProcessEntry(video, 0, args.frames, fps)
    samples = []
    stop = threading.Event()
    proc = psutil.Process()
    before = {"rss_bytes": proc.memory_info().rss, **_smi()}
    sampler = threading.Thread(target=sample_loop, args=(os.getpid(), stop, samples, cpu_topology()),
                               daemon=True)
    start = time.perf_counter()
    ok = False
    sampler.start()
    try:
        core.batch_process_regular("Files", [entry], masks, "", True, None, cfg.restore_original_mouth,
                                   1, None, swap_model=swapper)
        records = getattr(g, "last_finalize", ()) or ()
        for record in records:
            telemetry.set_finalize(record)
        out_file = (records[-1].get("output") if records else None) or entry.finalname
        ok = bool(out_file and os.path.isfile(out_file))
    finally:
        elapsed = time.perf_counter() - start
        stop.set()
        sampler.join()
        summary = telemetry.end_run(ok=ok)
        data = {"workload": work, "seconds": elapsed, "stages": summary,
                "before_render": before, "after_render": {"rss_bytes": proc.memory_info().rss, **_smi()},
                "memory_and_utilization_samples": samples}
        (out / "certification.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    stage3 = summary.get("stages", {}).get(telemetry.STAGE_3_MAIN_SWAP, {})
    if not (ok and summary.get("ok") and stage3.get("frames_retired") == args.frames
            and (stage3.get("faces_swapped") or 0) > 0):
        parser.exit(1, "Render, frame custody, or face swap verification failed\n")


if __name__ == "__main__":
    main()
