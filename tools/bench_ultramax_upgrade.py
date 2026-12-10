"""GPU latency and VRAM stability benchmark for the UltraMax realism pipeline (Stage 5)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

_APP_DIR = Path(__file__).resolve().parents[1] / "app"
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

import torch

from roop.processors.ultramax_realism import (
    FrequencySplitEnhancerStabiliser,
    apply_ultramax_realism_torch,
    clear_ultramax_realism_cache,
    linear_alpha_blend_torch,
    nyquist_prefilter_for_warpback_torch,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enh = torch.rand((1, 3, args.size, args.size), dtype=torch.float32, device=device)
    tgt = torch.rand((1, 3, args.size, args.size), dtype=torch.float32, device=device)
    mask = torch.ones((1, 1, args.size, args.size), dtype=torch.float32, device=device)
    stab = FrequencySplitEnhancerStabiliser(alpha=0.35, split_sigma=3.2)

    for _ in range(args.warmup):
        y = apply_ultramax_realism_torch(enh, tgt, valid_skin_mask=mask)
        y = stab.update_torch(y, track_id=0)
        y = nyquist_prefilter_for_warpback_torch(y, scale_to_target=0.5)
        _ = linear_alpha_blend_torch(y, tgt, mask)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        vram_start_mb = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
    else:
        vram_start_mb = 0.0

    t0 = time.perf_counter()
    for _ in range(args.iters):
        y = apply_ultramax_realism_torch(enh, tgt, valid_skin_mask=mask)
    if device.type == "cuda":
        torch.cuda.synchronize()
    realism_ms = (time.perf_counter() - t0) * 1000.0 / args.iters

    t1 = time.perf_counter()
    for _ in range(args.iters):
        y = apply_ultramax_realism_torch(enh, tgt, valid_skin_mask=mask)
        y = stab.update_torch(y, track_id=0)
        y = nyquist_prefilter_for_warpback_torch(y, scale_to_target=0.5)
        _ = linear_alpha_blend_torch(y, tgt, mask)
    if device.type == "cuda":
        torch.cuda.synchronize()
        vram_end_mb = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
        vram_peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    else:
        vram_end_mb = vram_peak_mb = 0.0

    full_ms = (time.perf_counter() - t1) * 1000.0 / args.iters
    stab.reset()
    clear_ultramax_realism_cache()

    report = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "size": args.size,
        "iters": args.iters,
        "realism_pass_ms_per_face": round(realism_ms, 3),
        "full_realism_plus_stab_composite_ms_per_face": round(full_ms, 3),
        "vram_start_mb": round(vram_start_mb, 2),
        "vram_end_mb": round(vram_end_mb, 2),
        "vram_creep_mb": round(vram_end_mb - vram_start_mb, 2),
        "vram_peak_mb": round(vram_peak_mb, 2),
    }
    print(json.dumps(report, indent=2))
    assert report["vram_creep_mb"] < 4.0, f"VRAM creep detected: {report['vram_creep_mb']} MB"


if __name__ == "__main__":
    main()
