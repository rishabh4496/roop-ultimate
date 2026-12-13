"""Stage 5: does switching restorer / swapper between renders give the VRAM back?

    app/env/Scripts/python.exe tools/stage5_switch_probe.py --out DIR

Renders the first 40 frames of the Stage 5 gate clip's single-face shot (frames 60-99) once per step, in ONE
process, switching the enhancer (and once the swapper) between steps the way the UI does (new options, same
ProcessMgr), and records NVML used memory of the card after each render. A model that is not released shows as
used memory that keeps growing step over step; a released one returns to the level of the earlier step with the
same models.
"""
import argparse
import json
import os
import subprocess
import sys
import time

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
sys.path.insert(0, os.path.join(APP, "tests"))

STEPS = [("hyperswap", "GPEN 256"), ("hyperswap", "Codeformer"), ("hyperswap", "GFPGAN"),
         ("hyperswap", "GPEN 256"), ("inswapper", "GPEN 256"), ("hyperswap", "GPEN 256")]


def used_mb():
    import pynvml
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    return round(pynvml.nvmlDeviceGetMemoryInfo(h).used / 2 ** 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clip = args.clip or os.path.join(args.out, "switch_clip.mp4")
    if not os.path.isfile(clip):
        gate = os.path.join(os.path.dirname(os.path.abspath(args.out)), "stage5_gate_clip.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", gate, "-vf", "select='between(n,60,99)'",
                        "-vsync", "0", "-c:v", "libx264", "-crf", "14", clip], check=True)
    import roop.globals as g
    from roop.benchmark import regression as rg
    from roop.core import get_processing_plugins
    from api import map_mask_engines
    base = used_mb()
    setup = rg.prepare_pipeline(20, rg.default_source(), print)
    target, _ = rg.capture_target(clip)
    rows = [dict(step="startup", used_mb=used_mb(), base_mb=base)]
    engines = rg.engine_list(map_mask_engines(g.CFG.mask_engine, getattr(g.CFG, "mask_engine_2", "None"), ""))
    for i, (swap, enh) in enumerate(STEPS):
        g.selected_enhancer = enh
        setup.options.swap_model = swap
        setup.options.processors = get_processing_plugins(engines, swap_model=swap)
        t0 = time.perf_counter()
        out, log = rg.render(setup, clip, target, os.path.join(args.out, f"s{i}"))
        try:
            import torch
            peak_torch = round(torch.cuda.max_memory_reserved() / 2 ** 20)
        except Exception:
            peak_torch = None
        rows.append(dict(step=i, swap=swap, enhancer=enh, used_mb=used_mb(), swapped=len(log),
                         wall_s=round(time.perf_counter() - t0, 1), torch_reserved_peak_mb=peak_torch,
                         processors=list(setup.options.processors.keys())))
        print("[switch-probe] " + json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(os.path.join(args.out, "switch.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
