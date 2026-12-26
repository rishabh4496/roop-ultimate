"""Install OSDFace into this sidecar's isolated Python environment."""

import concurrent.futures
import hashlib
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / ".venv"
REPO = HERE / "OSDFace"
WEIGHTS = HERE / "weights"
REPO_URL = "https://github.com/jkwang28/OSDFace.git"
REPO_COMMIT = "36114e227583d9ec06be047dede166112327e696"
BASE_REVISION = "967325ddb7b8149b35a10c8a147f79a77ece7472"
BASE_URL = "https://modelscope.cn/models/stabilityai/stable-diffusion-2-1-base/resolve/" + BASE_REVISION

# OSDFace files come from the Google Drive folder linked by the authors' README.
DRIVE_FILES = {
    "associate_2.ckpt": ("1ZY1CT9uEWv_1Lhp4a9a595yI_OhlJp0C", 1874023023, "d51ff7f0ddb0bd84b20b75b261ef01618ca6c3fded63f7b612be9e2d38257b23"),
    "embedding_change_weights.pth": ("1FIB-Pmh2XKbcKE-t-78pVTOPcxLzTjT3", 1580312, "3b13ab83fed678ed15cdc5acdf36a948630ea197a0d3bfcd693c040dd4d59876"),
    "pytorch_lora_weights.safetensors": ("1fQd4HmKy30d5u3Xgkz3q6yxrC5086nFB", 67853416, "bf7095b4d79f3e991eb6b27774e44e23cbee73998e1e5afa0bfab5e8cb9c834e"),
}

MODEL_FILES = {
    "scheduler/scheduler_config.json": (346, "11ac5627d7df0fa344b875c4b5722b1767a8a2aa1684c2cf8b4d614300127234"),
    "unet/config.json": (911, "ce0c6d379e3b1d3e1f79338de70c80a1e36f17a6372439a8249b6fb0dfa1b608"),
    "unet/diffusion_pytorch_model.fp16.safetensors": (1731904736, "28ec9cf3b239c0751c201b1f6fb46b551df5862731b30a37aa1360101cb3fbab"),
    "vae/config.json": (553, "424117cb534ce03497c41305ed868980123917b2b6abba4bbaa615e968772903"),
    "vae/diffusion_pytorch_model.fp16.safetensors": (167335342, "3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a"),
}


def run(args, **kwargs):
    print("+", " ".join(str(arg) for arg in args), flush=True)
    subprocess.run([str(arg) for arg in args], check=True, **kwargs)


def venv_python():
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ensure_repo():
    if not (REPO / ".git").is_dir():
        run(["git", "clone", "--no-checkout", REPO_URL, REPO])
        run(["git", "-C", REPO, "fetch", "--depth", "1", "origin", REPO_COMMIT])
        run(["git", "-C", REPO, "checkout", "--detach", REPO_COMMIT])
    else:
        remote = subprocess.check_output(["git", "-C", REPO, "remote", "get-url", "origin"], text=True).strip()
        commit = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
        if remote.rstrip("/").removesuffix(".git") != REPO_URL.removesuffix(".git") or commit != REPO_COMMIT:
            raise RuntimeError(f"refusing unexpected OSDFace checkout: {remote} at {commit}")


def patch_safe_checkpoint_load():
    path = REPO / "lq_embed" / "inference.py"
    source = path.read_text(encoding="utf-8")
    safe = 'torch.load(args.img_encoder_weight, weights_only=True, map_location="cpu")'
    unsafe = safe.replace("True", "False")
    if safe in source:
        return
    if source.count(unsafe) != 1:
        raise RuntimeError("OSDFace checkpoint loader changed; inspect it before setup")
    path.write_text(source.replace(unsafe, safe), encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _drive_url(file_id):
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    response = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60)
    if "text/html" not in response.headers.get("Content-Type", ""):
        final_url = response.geturl()
        response.close()
        return final_url
    body = response.read().decode("utf-8", "replace")
    action = re.search(r'<form[^>]+action="([^"]+)"', body)
    fields = dict(re.findall(r'<input[^>]+name="([^"]+)"[^>]+value="([^"]*)"', body))
    if not action or not fields.get("confirm"):
        raise RuntimeError("Google Drive did not return its public download confirmation")
    return action.group(1) + "?" + urllib.parse.urlencode(fields)


def _download_drive(file_id, destination, expected_size):
    chunk_size = 64 * 1024 * 1024
    parts = destination.with_name(destination.name + ".ranges")
    parts.mkdir(parents=True, exist_ok=True)
    count = (expected_size + chunk_size - 1) // chunk_size

    def fetch(index):
        start = index * chunk_size
        end = min(expected_size - 1, start + chunk_size - 1)
        part = parts / f"{index:03d}.part"
        wanted = end - start + 1
        if part.is_file() and part.stat().st_size == wanted:
            return
        # Drive's confirmation UUID is single-use, so acquire one per range.
        url = _drive_url(file_id)
        request = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"
        })
        with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as output:
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                f"bytes {start}-{end}/"
            ):
                raise RuntimeError(f"Google Drive returned an invalid range for {destination.name}")
            size = 0
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                output.write(block)
                size += len(block)
            if size != wanted:
                raise RuntimeError(f"short Google Drive range for {destination.name}: {size} != {wanted}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, range(count)))
    temp = destination.with_name(destination.name + ".part")
    with temp.open("wb") as output:
        for index in range(count):
            with (parts / f"{index:03d}.part").open("rb") as source:
                shutil.copyfileobj(source, output, 4 * 1024 * 1024)
    shutil.rmtree(parts)
    return temp


def download(url, destination, expected_size, expected_sha256, drive_id=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if expected_sha256 == "TO_BE_FILLED":
        raise RuntimeError(f"missing pinned SHA-256 for {destination.name}")
    if destination.is_file() and destination.stat().st_size == expected_size and sha256(destination) == expected_sha256:
        print(f"verified {destination.relative_to(HERE)}", flush=True)
        return

    temp = destination.with_name(destination.name + ".part")
    temp.unlink(missing_ok=True)
    if drive_id:
        temp = _download_drive(drive_id, destination, expected_size)
    else:
        response = urllib.request.urlopen(url, timeout=90)
        digest = hashlib.sha256()
        size = 0
        try:
            with response, temp.open("wb") as output:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    digest.update(block)
                    size += len(block)
            if size != expected_size or digest.hexdigest() != expected_sha256:
                raise RuntimeError(f"artifact mismatch for {destination.name}: {size} bytes, sha256={digest.hexdigest()}")
            temp.replace(destination)
            print(f"downloaded {destination.relative_to(HERE)} ({size} bytes, sha256={digest.hexdigest()})", flush=True)
        finally:
            temp.unlink(missing_ok=True)
        return

    digest = hashlib.sha256()
    try:
        with temp.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        size = temp.stat().st_size
        actual_sha = digest.hexdigest()
        if size != expected_size or actual_sha != expected_sha256:
            raise RuntimeError(f"artifact mismatch for {destination.name}: {size} bytes, sha256={actual_sha}")
        temp.replace(destination)
        print(f"downloaded {destination.relative_to(HERE)} ({size} bytes, sha256={actual_sha})", flush=True)
    finally:
        temp.unlink(missing_ok=True)


def install_artifacts():
    osd = WEIGHTS / "OSDFace"
    for name, (file_id, size, digest) in DRIVE_FILES.items():
        download("", osd / name, size, digest, drive_id=file_id)
    base = WEIGHTS / "stable-diffusion-2-1-base"
    for rel, (size, digest) in MODEL_FILES.items():
        download(f"{BASE_URL}/{rel}", base / rel, size, digest)


def main():
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError("run setup with Python 3.10 (the upstream tested version)")
    ensure_repo()
    patch_safe_checkpoint_load()
    if not venv_python().is_file():
        run([sys.executable, "-m", "venv", VENV])
    py = venv_python()
    # The bundled Python 3.10 ensurepip is too old for this machine's TLS chain.
    run([sys.executable, "-m", "pip", "--python", py, "install", "--upgrade", "--no-cache-dir", "pip==26.2.1"])
    run([py, "-m", "pip", "install", "torch==2.4.0", "torchvision==0.19.0",
         "--index-url", "https://download.pytorch.org/whl/cu121"])
    run([py, "-m", "pip", "install", "-r", HERE / "requirements.txt"])
    install_artifacts()

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    run([py, "-c", "import torch, cv2, diffusers, transformers; assert torch.version.cuda == '12.1'; print('imports OK; torch', torch.__version__, 'CUDA build', torch.version.cuda, 'device visible', torch.cuda.is_available())"], env=env)
    code = f"import sys;sys.path.insert(0,{str(HERE)!r});import server\ntry: server._enhance(b'bad')\nexcept ValueError as e: assert str(e)=='expected PNG input'\nelse: raise AssertionError('invalid PNG was accepted')\nprint('PNG contract check OK')"
    run([py, "-c", code], env=env)
    code = "import torch,sys; C=type('ModelCheckpoint',(),{'__module__':'pytorch_lightning.callbacks.model_checkpoint'}); torch.serialization.add_safe_globals([C]); x=torch.load(sys.argv[1],map_location='cpu',weights_only=True); assert isinstance(x,dict) and isinstance(x.get('state_dict'),dict); print('safe encoder checkpoint OK; tensors',len(x['state_dict']))"
    run([py, "-c", code, WEIGHTS / "OSDFace" / "associate_2.ckpt"], env=env)
    run([py, "-c", "import torch,sys; x=torch.load(sys.argv[1],map_location='cpu',weights_only=True); assert isinstance(x,dict); print('safe projection checkpoint OK; tensors',len(x))", WEIGHTS / "OSDFace" / "embedding_change_weights.pth"], env=env)
    print("OSDFace sidecar installed. Start with .venv\\Scripts\\python.exe server.py")


if __name__ == "__main__":
    main()
