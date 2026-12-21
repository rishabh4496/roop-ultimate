"""One-shot installer for the KEEP sidecar, when its complete closure is admitted.

Creates an ISOLATED virtual environment (so KEEP's basicsr-era dependency pins
can never conflict with the main app env), clones the official KEEP repo,
installs its requirements + a CUDA torch build, and downloads the released
checkpoint. The current rights registry blocks this setup because its source,
checkpoint, and dependency closure are not fully admitted. Every setup command
rechecks that admission before it can run.

Run from the `app` folder with the app's own (trusted) interpreter:
    env\\Scripts\\python.exe sidecar_keep\\setup_sidecar.py
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
APP_ROOT = os.path.dirname(HERE)
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from roop.artifact_registry import is_admitted, is_admitted_path, load_registry

VENV = os.path.join(HERE, ".venv")
REPO = os.path.join(HERE, "KEEP")
WEIGHTS = os.path.join(HERE, "weights")
REPO_URL = "https://github.com/jnjaby/KEEP.git"
WEIGHT_URLS = [
    # Official v1.0.0 release assets (verified 2026-07-19).
    "https://github.com/jnjaby/KEEP/releases/download/v1.0.0/KEEP-b76feb75.pth",
]
TORCH_INDEX = "https://download.pytorch.org/whl/cu121"


def _require_setup_admitted():
    if not is_admitted("keep-sidecar-runtime"):
        raise RuntimeError("KEEP setup is blocked until its source, weights, and dependency rights are admitted")


def run(cmd, **kw):
    _require_setup_admitted()
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def venv_python():
    if os.name == "nt":
        return os.path.join(VENV, "Scripts", "python.exe")
    return os.path.join(VENV, "bin", "python")


def _download_weight(url, destination):
    artifact_id = "keep-b76feb75"
    records = load_registry()
    record = records.get(artifact_id)
    if (record is None or not is_admitted(artifact_id)
            or url not in record["acquisition_urls"]):
        raise RuntimeError("KEEP checkpoint is blocked until its exact rights and acquisition metadata are admitted")
    expected = (Path(APP_ROOT).parent / record["path"]).resolve(strict=False)
    target = Path(destination).resolve(strict=False)
    if target != expected or not is_admitted_path(target):
        raise RuntimeError("KEEP checkpoint path is not the exact admitted repository path")
    if (type(record["expected_size_bytes"]) is not int or record["expected_size_bytes"] <= 0
            or not record["sha256"]):
        raise RuntimeError("KEEP checkpoint lacks a verified size and SHA-256")
    from roop.model_integrity import download_resumable
    return download_resumable(
        url,
        str(target),
        expected_size=record["expected_size_bytes"],
        expected_sha256=record["sha256"],
    )


def main():
    _require_setup_admitted()

    # 1. Isolated venv (uv is faster and ships with Pinokio; stdlib fallback).
    if not os.path.exists(venv_python()):
        uv = shutil.which("uv")
        if uv:
            run([uv, "venv", VENV, "--python", sys.executable])
        else:
            run([sys.executable, "-m", "venv", VENV])
    py = venv_python()

    def pip(*args):
        uv = shutil.which("uv")
        if uv:
            run([uv, "pip", "install", "--python", py, *args])
        else:
            run([py, "-m", "pip", "install", *args])

    # 2. Clone KEEP (idempotent).
    if not os.path.isdir(os.path.join(REPO, ".git")):
        run(["git", "clone", "--depth", "1", REPO_URL, REPO])

    # 3. Torch (CUDA) first, then the sidecar requirement set, then KEEP's own.
    pip("torch", "torchvision", "--index-url", TORCH_INDEX)
    pip("-r", os.path.join(HERE, "requirements.txt"))
    keep_reqs = os.path.join(REPO, "requirements.txt")
    if os.path.exists(keep_reqs):
        pip("-r", keep_reqs)

    # 4. Checkpoint(s), through the content-addressed transport only.
    for url in WEIGHT_URLS:
        dest = os.path.join(WEIGHTS, os.path.basename(url))
        _require_setup_admitted()
        _download_weight(url, dest)

    # 5. Smoke check: can the sidecar env import its stack?
    run([py, "-c", "import torch, basicsr; print('sidecar env OK — torch', torch.__version__, 'cuda', torch.cuda.is_available())"])
    print("\nKEEP sidecar installed. Select the 'KEEP (sidecar)' enhancer in the app.")


if __name__ == "__main__":
    main()
