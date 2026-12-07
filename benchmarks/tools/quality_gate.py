"""quality_gate.py <candidate.mp4> <reference.mp4> [--psnr-gate DB] [--ssim-gate X] [--json OUT]

FFmpeg SSIM / PSNR of a render against a reference render of the same clip, plus the stream metadata and frame
count that must not change (codec, pix_fmt, colour space / range / transfer / primaries, decoded frame count).

Per-frame numbers are kept, not just the averages: a frame written out of order or a dropped frame shows up as a
handful of frames with a collapsed PSNR (two different pictures), which an average over 3,000 frames hides.

Read the result against a NULL CONTROL: two renders of this pipeline with unchanged code differ by ~53.8 dB average
PSNR (benchmarks/02_stage1_2_results.md), because the GPU's reduction order is not deterministic. A candidate is
"indistinguishable from the reference" when its numbers sit at that floor, whatever a fixed dB gate says.

Needs ffmpeg/ffprobe on PATH, or FFMPEG / FFPROBE in the environment.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE", "ffprobe")
META = ("codec_name", "pix_fmt", "color_space", "color_range", "color_transfer", "color_primaries", "width", "height",
        "r_frame_rate")


def probe(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                          "stream=" + ",".join(META + ("nb_read_frames",)), "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"][0]


def compare(cand, ref):
    with tempfile.TemporaryDirectory() as td:
        ssim_f = os.path.join(td, "ssim.log").replace("\\", "/").replace(":", "\\:")
        psnr_f = os.path.join(td, "psnr.log").replace("\\", "/").replace(":", "\\:")
        graph = (f"[0:v]split[a1][a2];[1:v]split[b1][b2];"
                 f"[a1][b1]ssim=stats_file='{ssim_f}';[a2][b2]psnr=stats_file='{psnr_f}'")
        subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", cand, "-i", ref, "-lavfi", graph, "-f", "null", "-"],
                       capture_output=True, text=True, check=True)
        ssim = [float(m.group(1)) for m in re.finditer(r"All:([0-9.]+)", open(ssim_f.replace("\\:", ":")).read())]
        psnr = []
        for line in open(psnr_f.replace("\\:", ":")):
            m = re.search(r"psnr_avg:(\S+)", line)
            if m:
                v = m.group(1)
                psnr.append(float("inf") if v == "inf" else float(v))
    return ssim, psnr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("reference")
    ap.add_argument("--psnr-gate", type=float, default=42.0)
    ap.add_argument("--ssim-gate", type=float, default=0.995)
    ap.add_argument("--json")
    a = ap.parse_args()

    pc, pr = probe(a.candidate), probe(a.reference)
    ssim, psnr = compare(a.candidate, a.reference)
    finite = [p for p in psnr if p != float("inf")]
    # The average PSNR is the mean of per-frame MSE expressed in dB (what ffmpeg prints), not a mean of dB values.
    mse = [10 ** (-p / 10.0) for p in finite]
    psnr_avg = float("inf") if not mse else -10.0 * __import__("math").log10(sum(mse) / len(psnr))
    worst = sorted(range(len(psnr)), key=lambda i: psnr[i])[:5]
    res = {
        "candidate": a.candidate, "reference": a.reference,
        "frames": {"candidate": int(pc["nb_read_frames"]), "reference": int(pr["nb_read_frames"]),
                   "compared": len(psnr)},
        "metadata_match": {k: [pc.get(k), pr.get(k)] for k in META},
        "ssim_mean": sum(ssim) / len(ssim), "ssim_min": min(ssim),
        "psnr_avg_db": psnr_avg, "psnr_min_db": min(psnr) if psnr else None,
        "identical_frames": sum(1 for p in psnr if p == float("inf")),
        "worst_frames": [[i, psnr[i], ssim[i]] for i in worst],
        "frames_below_35db": sum(1 for p in psnr if p < 35.0),
    }
    meta_ok = all(v[0] == v[1] for v in res["metadata_match"].values())
    count_ok = res["frames"]["candidate"] == res["frames"]["reference"] == len(psnr)
    res["gates"] = {"metadata": meta_ok, "frame_count": count_ok,
                    f"ssim>={a.ssim_gate}": res["ssim_mean"] >= a.ssim_gate,
                    f"psnr>={a.psnr_gate}": res["psnr_avg_db"] >= a.psnr_gate}
    print(f"{os.path.basename(a.candidate)} vs {os.path.basename(a.reference)}: frames {res['frames']} | "
          f"SSIM mean {res['ssim_mean']:.5f} min {res['ssim_min']:.5f} | PSNR avg {res['psnr_avg_db']:.2f} dB "
          f"min {res['psnr_min_db']:.2f} | identical {res['identical_frames']} | <35 dB {res['frames_below_35db']}")
    print("  worst frames (index, PSNR, SSIM):", [[i, round(p, 2), round(s, 4)] for i, p, s in res["worst_frames"]])
    for k, (c, r) in res["metadata_match"].items():
        if c != r:
            print(f"  METADATA DIFFERS {k}: {c} vs {r}")
    print("  gates:", res["gates"])
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=str)
    return 0 if all(res["gates"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
