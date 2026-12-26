"""Repeatable, pinned installer for the SeedVR2 3B sidecar.

Creates an ISOLATED virtual environment at app/sidecar_seedvr2/.venv (never
touches app/env), clones numz/ComfyUI-SeedVR2_VideoUpscaler at a pinned commit,
verifies bundled embedding and license hashes, installs a CUDA PyTorch build +
requirements.txt into .venv, and downloads ONLY the pinned 3B weights (fp16,
fp8_e4m3fn) plus the shared fp16 VAE from numz/SeedVR2_comfyUI with exact
byte-size and SHA-256 verification.

Usage (from anywhere):
    python app/sidecar_seedvr2/setup_sidecar.py
    python app/sidecar_seedvr2/setup_sidecar.py --weights-only
    python app/sidecar_seedvr2/setup_sidecar.py --precision fp8
    python app/sidecar_seedvr2/setup_sidecar.py --env-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / ".venv"
REPO = HERE / "ComfyUI-SeedVR2_VideoUpscaler"
WEIGHTS = HERE / "weights"

# Pinned upstream repository (Apache-2.0).
REPO_URL = "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git"
REPO_COMMIT = "f7362118d67db1045f4374428a0f5c814c7d0b7a"

# Expected hashes of bundled files in REPO (pos_emb/neg_emb match ByteDance-Seed/SeedVR2-3B).
REPO_FILES = {
    "LICENSE": (
        11535,
        "fa62fea050d25dbb5915b80cbb0a27b43317fe3c3fc614c0142b7d7429b24a3c",
    ),
    "pos_emb.pt": (
        595100,
        "fa07a14844314772266b66c3b95deb0027696d8fe7065721263db5176f45d799",
    ),
    "neg_emb.pt": (
        656540,
        "6a43e5800ef2354f1c156d27535834da055cbec8248298b8923492bba2076581",
    ),
}

# Pinned Hugging Face revision (Apache-2.0). 3B + shared VAE only; NO 7B weights.
HF_REPO = "numz/SeedVR2_comfyUI"
HF_REVISION = "09ced71023636e9bc8cdf9cdecfb2625d1e691e8"
HF_FILES = {
    "seedvr2_ema_3b_fp8_e4m3fn.safetensors": (
        3391544696,
        "3bf1e43ebedd570e7e7a0b1b60d6a02e105978f505c8128a241cde99a8240cff",
    ),
    "seedvr2_ema_3b_fp16.safetensors": (
        6783018808,
        "2fd0e03a3dad24e07086750360727ca437de4ecd456f769856e960ae93e2b304",
    ),
    "ema_vae_fp16.safetensors": (
        501324814,
        "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1",
    ),
}

TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
CHUNK_BYTES = 8 * 1024 * 1024


def _venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _find_uv() -> str | None:
    uv = shutil.which("uv")
    if uv:
        return uv
    # Pinokio bundles uv here on Windows.
    if os.name == "nt":
        for root in (os.environ.get("PINOKIO_HOME"), str(HERE.parents[3])):
            if not root:
                continue
            cand = Path(root) / "bin" / "miniforge" / "Library" / "bin" / "uv.exe"
            if cand.is_file():
                return str(cand)
    return None


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, env=env)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_file(path: Path, expected_size: int, expected_sha256: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing expected file: {path}")
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"{path.name}: size mismatch (got {actual_size}, expected {expected_size})"
        )
    actual_sha = _sha256_file(path)
    if actual_sha != expected_sha256:
        raise RuntimeError(
            f"{path.name}: SHA-256 mismatch (got {actual_sha}, expected {expected_sha256})"
        )


def _clone_and_pin_repo() -> None:
    if not (REPO / ".git").is_dir():
        _run(["git", "clone", "--no-checkout", REPO_URL, str(REPO)])
    try:
        head = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip()
    except subprocess.CalledProcessError:
        head = ""
    if head != REPO_COMMIT:
        try:
            _run(["git", "-C", str(REPO), "checkout", "--detach", REPO_COMMIT])
        except subprocess.CalledProcessError:
            _run(["git", "-C", str(REPO), "fetch", "--depth", "1", "origin", REPO_COMMIT])
            _run(["git", "-C", str(REPO), "checkout", "--detach", REPO_COMMIT])
    head = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != REPO_COMMIT:
        raise RuntimeError(f"expected commit {REPO_COMMIT}, got {head}")
    for rel, (size, sha) in REPO_FILES.items():
        _verify_file(REPO / rel, size, sha)
    print(f"[repo] pinned at {REPO_COMMIT} (LICENSE, pos_emb.pt, neg_emb.pt verified)", flush=True)


def _create_venv_and_install() -> None:
    py = _venv_python()
    uv = _find_uv()
    if not py.is_file():
        if uv:
            _run([uv, "venv", str(VENV), "--python", "3.10"])
        else:
            _run([sys.executable, "-m", "venv", str(VENV)])
    if not py.is_file():
        raise RuntimeError(f"venv python missing after creation: {py}")

    def pip_install(*args: str) -> None:
        if uv:
            _run([uv, "pip", "install", "--python", str(py), *args])
        else:
            _run([str(py), "-m", "pip", "install", *args])

    pip_install("torch", "torchvision", "--index-url", TORCH_INDEX)
    pip_install("-r", str(HERE / "requirements.txt"))

    # Keep smoke check off the GPU.
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    _run(
        [
            str(py),
            "-c",
            (
                "import torch, torchvision, safetensors, diffusers, peft, "
                "omegaconf, einops, cv2, gguf, psutil, rotary_embedding_torch; "
                "print('sidecar_seedvr2 env OK:', torch.__version__, 'cuda_build:', torch.version.cuda)"
            ),
        ],
        env=env,
    )


def _download_resumable(url: str, dest: Path, expected_size: int, expected_sha256: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == expected_size:
        if _sha256_file(dest) == expected_sha256:
            print(f"[weights] OK (already verified): {dest.name}", flush=True)
            return
        print(f"[weights] hash mismatch, re-downloading: {dest.name}", flush=True)
        dest.unlink()

    part = dest.with_name(dest.name + ".part")
    existing = part.stat().st_size if part.is_file() else 0
    if existing > expected_size:
        part.unlink()
        existing = 0

    headers = {"User-Agent": "roop-ultimate-seedvr2-setup/1.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    print(f"[weights] downloading {dest.name} ({expected_size / 1e9:.2f} GB) from {url}", flush=True)
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        if existing > 0 and status != 206:
            existing = 0
            part.unlink(missing_ok=True)
        mode = "ab" if existing > 0 else "wb"
        written = existing
        last_pct = -1
        with part.open(mode) as f:
            while True:
                chunk = resp.read(CHUNK_BYTES)
                if not chunk:
                    break
                f.write(chunk)
                written += len(chunk)
                pct = int(written * 100 / expected_size) if expected_size else 100
                if pct >= last_pct + 5 or written == expected_size:
                    last_pct = pct
                    print(
                        f"  {dest.name}: {pct:3d}% ({written / 1e6:.1f}/{expected_size / 1e6:.1f} MB)",
                        flush=True,
                    )

    _verify_file(part, expected_size, expected_sha256)
    os.replace(part, dest)
    print(f"[weights] verified: {dest.name}", flush=True)


def _write_validation_cache(downloaded: list[str]) -> None:
    cache_path = WEIGHTS / ".validation_cache.json"
    cache = {}
    if cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    for name in downloaded:
        fp = WEIGHTS / name
        if fp.is_file():
            st = fp.stat()
            cache[name] = {
                "size": st.st_size,
                "mtime": st.st_mtime,
                "hash": HF_FILES[name][1],
            }
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def _download_weights(precision: str) -> None:
    wanted = ["ema_vae_fp16.safetensors"]
    if precision in ("fp8", "both"):
        wanted.append("seedvr2_ema_3b_fp8_e4m3fn.safetensors")
    if precision in ("fp16", "both"):
        wanted.append("seedvr2_ema_3b_fp16.safetensors")
    for name in wanted:
        size, sha = HF_FILES[name]
        url = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{name}"
        _download_resumable(url, WEIGHTS / name, size, sha)
    _write_validation_cache(wanted)


def main() -> None:
    parser = argparse.ArgumentParser(description="Install isolated SeedVR2 3B sidecar.")
    parser.add_argument(
        "--precision",
        choices=("fp8", "fp16", "both"),
        default="both",
        help="Which 3B DiT checkpoint(s) to download alongside ema_vae_fp16.safetensors.",
    )
    parser.add_argument("--weights-only", action="store_true", help="Only download/verify weights.")
    parser.add_argument("--env-only", action="store_true", help="Only clone repo and build .venv.")
    args = parser.parse_args()

    if not args.weights_only:
        _clone_and_pin_repo()
        _create_venv_and_install()
    if not args.env_only:
        _download_weights(args.precision)
    print("\nSeedVR2 3B sidecar setup complete.", flush=True)


if __name__ == "__main__":
    main()
