"""Thin CLI wrapper over ComfyUI-SeedVR2_VideoUpscaler/inference_cli.py.

Runs the native CLI inside app/sidecar_seedvr2/.venv with 12GB-safe defaults
(block swap, CPU offload, tiled VAE, fixed seed) and optionally muxes the
original video's audio track back (the native CLI's writer drops audio).

Usage:
    python app/sidecar_seedvr2/run_seedvr2.py input.mp4 output.mp4 1080
    python app/sidecar_seedvr2/run_seedvr2.py input.png output.png 1080 --model fp16
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / ".venv"
REPO = HERE / "ComfyUI-SeedVR2_VideoUpscaler"
CLI = REPO / "inference_cli.py"
WEIGHTS = HERE / "weights"

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"}
MODELS = {
    "fp8": "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
    "fp16": "seedvr2_ema_3b_fp16.safetensors",
}


def _sanitized_env() -> dict[str, str]:
    """Strip host-venv DLL paths and Torch allocator vars so .venv stays isolated."""
    env = dict(os.environ)
    app_env = str((HERE.parent / "env").resolve()).lower()
    if "PATH" in env:
        clean_parts = []
        for part in env["PATH"].split(os.pathsep):
            norm = os.path.normcase(os.path.normpath(part)) if part else ""
            if norm and norm.startswith(os.path.normcase(app_env)):
                continue
            clean_parts.append(part)
        env["PATH"] = os.pathsep.join(clean_parts)
    for var in ("PYTORCH_CUDA_ALLOC_CONF", "CUDA_MODULE_LOADING", "KMP_DUPLICATE_LIB_OK", "PYTHONPATH"):
        env.pop(var, None)
    return env


def _venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _has_audio_stream(path: Path) -> bool:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False
    res = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0 and bool(res.stdout.strip())


def _mux_audio(video_in: Path, audio_src: Path, out_path: Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not _has_audio_stream(audio_src):
        return False
    tmp = out_path.with_name(out_path.stem + ".mux" + out_path.suffix)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-y",
        "-i",
        str(video_in),
        "-i",
        str(audio_src),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-shortest",
        str(tmp),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
        os.replace(tmp, out_path)
        return True
    tmp.unlink(missing_ok=True)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SeedVR2 3B restoration on a whole video or image with 12GB-safe defaults."
    )
    parser.add_argument("input", type=Path, help="Input video or image file.")
    parser.add_argument("output", type=Path, help="Output video or image file path.")
    parser.add_argument("resolution", type=int, nargs="?", default=1080, help="Target short-side px.")
    parser.add_argument("--model", choices=("fp8", "fp16"), default="fp8", help="3B precision (default: fp8).")
    parser.add_argument("--seed", type=int, default=42, help="Fixed seed (default: 42).")
    parser.add_argument("--batch-size", type=int, default=5, help="Frames per batch (4n+1; default: 5).")
    parser.add_argument("--chunk-size", type=int, default=33, help="Streaming chunk size for videos (default: 33).")
    parser.add_argument("--temporal-overlap", type=int, default=3, help="Chunk overlap frames (default: 3).")
    parser.add_argument("--blocks-to-swap", type=int, default=None, help="Override DiT blocks to swap (0-32).")
    parser.add_argument("--vae-tile-size", type=int, default=512, help="VAE encode/decode tile size (default: 512).")
    parser.add_argument("--vae-tile-overlap", type=int, default=64, help="VAE tile overlap (default: 64).")
    parser.add_argument(
        "--color-correction",
        choices=("lab", "wavelet", "wavelet_adaptive", "hsv", "adain", "none"),
        default="lab",
    )
    parser.add_argument("--no-audio", action="store_true", help="Do not mux audio back onto video outputs.")
    parser.add_argument("--debug", action="store_true", help="Enable upstream verbose debug logging.")
    args = parser.parse_args()

    py = _venv_python()
    if not py.is_file() or not CLI.is_file():
        raise SystemExit(
            f"SeedVR2 sidecar is not installed. Run: python {HERE / 'setup_sidecar.py'}"
        )

    inp = args.input.resolve()
    out = args.output.resolve()
    if not inp.is_file():
        raise SystemExit(f"input not found: {inp}")
    out.parent.mkdir(parents=True, exist_ok=True)

    is_video = inp.suffix.lower() in VIDEO_EXTS
    blocks_to_swap = args.blocks_to_swap
    if blocks_to_swap is None:
        # 12GB-safe defaults (leaves headroom when another app holds VRAM).
        blocks_to_swap = 24 if args.model == "fp8" else 32

    use_ffmpeg = shutil.which("ffmpeg") is not None
    raw_out = out.with_name(out.stem + ".silent" + out.suffix) if (is_video and not args.no_audio and use_ffmpeg) else out

    cmd = [
        str(py),
        str(CLI),
        str(inp),
        "--output",
        str(raw_out),
        "--output_format",
        "mp4" if is_video else "png",
        "--model_dir",
        str(WEIGHTS),
        "--dit_model",
        MODELS[args.model],
        "--resolution",
        str(args.resolution),
        "--batch_size",
        str(args.batch_size if is_video else 1),
        "--seed",
        str(args.seed),
        "--color_correction",
        args.color_correction,
        "--dit_offload_device",
        "cpu",
        "--vae_offload_device",
        "cpu",
        "--tensor_offload_device",
        "cpu",
        "--blocks_to_swap",
        str(blocks_to_swap),
        "--swap_io_components",
        "--vae_encode_tiled",
        "--vae_encode_tile_size",
        str(args.vae_tile_size),
        "--vae_encode_tile_overlap",
        str(args.vae_tile_overlap),
        "--vae_decode_tiled",
        "--vae_decode_tile_size",
        str(args.vae_tile_size),
        "--vae_decode_tile_overlap",
        str(args.vae_tile_overlap),
        "--video_backend",
        "ffmpeg" if use_ffmpeg else "opencv",
    ]
    if is_video and args.chunk_size > 0:
        cmd.extend(["--chunk_size", str(args.chunk_size), "--temporal_overlap", str(args.temporal_overlap)])
    if args.debug:
        cmd.append("--debug")

    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(REPO), env=_sanitized_env())

    if raw_out != out:
        if _mux_audio(raw_out, inp, out):
            raw_out.unlink(missing_ok=True)
            print(f"[seedvr2] audio preserved: {out}", flush=True)
        else:
            os.replace(raw_out, out)
            print(f"[seedvr2] no audio stream muxed (kept video only): {out}", flush=True)


if __name__ == "__main__":
    main()
