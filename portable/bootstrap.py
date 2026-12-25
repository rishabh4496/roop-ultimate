"""Portable runtime bootstrap for Roop Ultimate (stdlib only).

run.bat / run.sh get uv and a uv-managed CPython 3.10 venv under
portable/runtime/, then hand over to this script, which runs inside that venv:

  1. installs the Python dependencies -- the same steps as install.js, in the
     same order, with app/provision_runtime.py choosing the GPU wheels (PyTorch
     CUDA 12.8, ONNX Runtime GPU, TensorRT 10.9) for the hardware it finds;
  2. provides static FFmpeg binaries under portable/runtime/ffmpeg/bin;
  3. makes sure the React build and config.yaml exist;
  4. starts `app/run.py --ui react`, forwarding any arguments it does not own,
     and opens the browser as soon as the API answers -- early enough that the
     model splash screen shows the first-run downloads.

A dependency stamp (portable/runtime/deps.json) makes step 1 a no-op until
requirements.txt, provision_runtime.py or this file changes.

OFFLINE BUNDLES.  `--build-bundle` downloads every wheel provisioning would
install on this machine into portable/wheels/, plus the uv and FFmpeg archives
into portable/vendor/.  Together with portable/runtime/python (the uv-managed
interpreter, which is relocatable -- unlike a venv) the folder then installs
with no network at all; the venv is always rebuilt on the target machine.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import ntpath
import os
import platform
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import webbrowser
import zipfile

BOOTSTRAP_VERSION = 1
PORTABLE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PORTABLE)
APP = os.path.join(ROOT, "app")
UI = os.path.join(ROOT, "react-ui")
UI_V2 = os.path.join(ROOT, "react-ui-v2")
RT = os.path.join(PORTABLE, "runtime")
WHEELS = os.path.join(PORTABLE, "wheels")
VENDOR = os.path.join(PORTABLE, "vendor")
FFMPEG_DIR = os.path.join(RT, "ffmpeg", "bin")
STAMP = os.path.join(RT, "deps.json")
IS_WIN = os.name == "nt"
EXE = ".exe" if IS_WIN else ""
_MAX_FFMPEG_BINARY_BYTES = 512 * 1024 * 1024

# FFmpeg the app is validated against (8.1.x): (url, SHA-256) per platform, tried in
# order; ROOP_FFMPEG_URL (+ ROOP_FFMPEG_SHA256) overrides. Digests were measured on
# 2026-12-20 from downloads of exactly these URLs. Windows (GyanD) and Linux (BtbN)
# digests equal the sha256 GitHub publishes for the release asset; evermeet.cx
# publishes no checksum, so its two pins are trust-on-first-download (the server
# redirects to e.deolaha.ca:4242). BtbN prunes old autobuild tags, so the Linux
# URL can 404 later: re-pin from a newer autobuild instead of floating on `latest`.
FFMPEG_PINS = {
    "Windows": [("https://github.com/GyanD/codexffmpeg/releases/download/8.1.2/"
                 "ffmpeg-8.1.2-essentials_build.zip",
                 "db580001caa24ac104c8cb856cd113a87b0a443f7bdf47d8c12b1d740584a2ec")],
    "Linux": [("https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-12-19-13-21/"
               "ffmpeg-n8.1.4-43-gfc652537fd-linux64-gpl-8.1.tar.xz",
               "7148feebc565bc7d50d7e20323a8246de80da9c17547f70e0d7061dc081ea883")],
    "Darwin": [("https://evermeet.cx/ffmpeg/ffmpeg-8.1.2.zip",
                "e91df72a1ee7c26606f90dd2dd4dcccc6a75140ff9ea6fdd50faae828b82ba69"),
               ("https://evermeet.cx/ffmpeg/ffprobe-8.1.2.zip",
                "399b93f0b9862f69767afa343e90c2f48d7e7958cadbb6deb76a012d0e3b7ce3")],
}
FFMPEG_URLS = {system: [url for url, _ in pins] for system, pins in FFMPEG_PINS.items()}
_FFMPEG_PINNED_SHA256 = {url: digest for pins in FFMPEG_PINS.values() for url, digest in pins}

# install.js installs these after torch, with --no-deps, so the torch / numpy
# / OpenCV already in the env are never touched.
SAM2_PACKAGES = ["sam2", "hydra-core", "omegaconf==2.3.0", "iopath", "portalocker",
                 "antlr4-python3-runtime==4.9.3"]
# TAPNext++, the commit install.js pins. An archive, because a portable machine may have no git; an offline
# install takes the wheel by name, since a URL would go to the network even with --no-index.
TAPNET_URL = "tapnet @ https://github.com/google-deepmind/tapnet/archive/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b.zip"
TAPNET_WHEEL = "tapnet==0.1.0"
ONNXCONVERTER_PIN = "onnxconverter-common==1.16.0"
NUMPY_PIN = "numpy==1.26.4"


def log(message: str) -> None:
    print("[portable] " + message, flush=True)


def uv_exe() -> str:
    found = os.environ.get("ROOP_PORTABLE_UV")
    if found and os.path.isfile(found):
        return found
    local = os.path.join(RT, "uv", "uv" + EXE)
    if os.path.isfile(local):
        return local
    found = shutil.which("uv")
    if found:
        return found
    raise SystemExit("[portable] uv not found; start through run.bat / run.sh")


def run(command, *, cwd=None, env=None, check=True) -> int:
    log("$ " + " ".join(str(c) for c in command))
    code = subprocess.call(command, cwd=cwd, env=env)
    if check and code != 0:
        raise SystemExit("[portable] command failed (exit %d): %s" % (code, command[0]))
    return code


def child_env(extra: dict | None = None) -> dict:
    env = dict(os.environ)
    paths = [FFMPEG_DIR, os.path.dirname(uv_exe()), os.path.dirname(sys.executable)]
    env["PATH"] = os.pathsep.join(paths + [env.get("PATH", "")])
    env["VIRTUAL_ENV"] = os.path.dirname(os.path.dirname(sys.executable))
    env.update(extra or {})
    return env


# ── hardware ────────────────────────────────────────────────────────────────

def _provision_module():
    sys.path.insert(0, APP)
    try:
        import provision_runtime  # noqa: WPS433 -- app/ is not a package
        return provision_runtime
    finally:
        sys.path.remove(APP)


def hardware_vendor() -> str:
    try:
        return _provision_module().detect_hardware().vendor
    except Exception as exc:  # detection is advisory for the stamp only
        log("hardware detection failed (%s); assuming cpu" % exc)
        return "cpu"


# ── Python dependencies ─────────────────────────────────────────────────────

def _digest(*paths: str) -> str:
    h = hashlib.sha256(str(BOOTSTRAP_VERSION).encode())
    for path in paths:
        with open(path, "rb") as handle:
            h.update(handle.read())
    return h.hexdigest()


def bundle_info() -> dict | None:
    try:
        with open(os.path.join(WHEELS, "bundle.json"), "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _verify_sha256(path: str, expected_sha256: str | None) -> None:
    expected = (expected_sha256 or "").strip().lower()
    if not expected:
        return
    actual = _sha256_file(path)
    if actual != expected:
        raise RuntimeError(
            "SHA-256 mismatch for %s: expected %s, got %s"
            % (os.path.basename(path), expected, actual)
        )


def _bundle_files_sha256() -> dict[str, str]:
    digests: dict[str, str] = {}
    for folder, name, exts in (
        (WHEELS, "wheels", (".whl",)),
        (VENDOR, "vendor", (".zip", ".tar.gz", ".tar.xz", ".tgz")),
    ):
        if not os.path.isdir(folder):
            continue
        for entry in sorted(os.listdir(folder)):
            path = os.path.join(folder, entry)
            if os.path.isfile(path) and entry.endswith(exts):
                digests["%s/%s" % (name, entry)] = _sha256_file(path)
    dist = os.path.join(UI_V2, "dist")
    for root, _dirs, files in os.walk(dist):
        for entry in sorted(files):
            path = os.path.join(root, entry)
            digests["ui/" + os.path.relpath(path, dist).replace(os.sep, "/")] = _sha256_file(path)
    return digests


def _verify_bundle_files(info: dict, *, prefix: str | None = None) -> None:
    files_sha256 = info.get("files_sha256")
    if files_sha256 is None:
        return
    if not isinstance(files_sha256, dict):
        raise RuntimeError("bundle.json files_sha256 must be a mapping")
    roots = {"wheels": WHEELS, "vendor": VENDOR}
    for rel, expected in sorted(files_sha256.items()):
        norm = str(rel).replace("\\", "/")
        if prefix and not norm.startswith(prefix):
            continue
        parts = norm.split("/")
        nested = parts[0] == "ui" and len(parts) >= 2
        if not (nested or (len(parts) == 2 and parts[0] in roots)) or any(p in ("", ".", "..") for p in parts[1:]):
            raise RuntimeError("invalid path in bundle.json files_sha256: %r" % (rel,))
        if (not isinstance(expected, str) or len(expected) != 64
                or any(char not in "0123456789abcdefABCDEF" for char in expected)):
            raise RuntimeError("invalid SHA-256 in bundle.json files_sha256: %r" % (rel,))
        path = os.path.join(UI_V2, "dist", *parts[1:]) if nested else os.path.join(roots[parts[0]], parts[1])
        if not os.path.isfile(path):
            raise RuntimeError("missing bundled file listed in bundle.json: %s" % norm)
        _verify_sha256(path, expected)


def _verify_offline_wheels(info: dict) -> None:
    files_sha256 = info.get("files_sha256")
    if files_sha256 is None:
        return
    if not isinstance(files_sha256, dict):
        raise RuntimeError("bundle.json files_sha256 must be a mapping")
    listed = {
        rel.replace("\\", "/").split("/", 1)[1]
        for rel in files_sha256
        if isinstance(rel, str) and rel.replace("\\", "/").startswith("wheels/")
    }
    unlisted = sorted(
        name for name in os.listdir(WHEELS)
        if name.lower().endswith(".whl") and os.path.isfile(os.path.join(WHEELS, name)) and name not in listed
    )
    if unlisted:
        raise RuntimeError("offline wheelhouse contains unlisted wheel(s): " + ", ".join(unlisted))


def _validate_bundle_host(info: dict) -> None:
    expected = {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    mismatches = [
        "%s=%r (host=%r)" % (k, info.get(k), v)
        for k, v in expected.items()
        if str(info.get(k) or "") != v
    ]
    if mismatches:
        raise SystemExit(
            "[portable] offline bundle does not match this host: "
            + ", ".join(mismatches)
        )


# Measured: the NVIDIA profile's venv is 9.5 GB. shortcut: other profiles are not
# measured, so they are not gated; add a figure when one is.
_MIN_FREE_GB = {"nvidia": 12}


def _require_disk_space(vendor: str) -> None:
    """Refuse a first install that cannot fit, before anything is downloaded."""
    need = _MIN_FREE_GB.get(vendor)
    if not need or importlib.util.find_spec("torch") is not None:
        return  # unmeasured profile, or already installed: a re-check needs little space
    free = shutil.disk_usage(ROOT).free / 1e9
    if free < need:
        raise SystemExit("[portable] not enough disk space: the %s install needs about "
                         "%d GB and %.1f GB is free on the drive holding %s"
                         % (vendor, need, free, ROOT))


def install_dependencies(*, offline: bool, force: bool) -> None:
    vendor = hardware_vendor()
    wheelhouse = WHEELS if os.path.isdir(WHEELS) and os.listdir(WHEELS) else None
    bundle_path = os.path.join(WHEELS, "bundle.json")
    key = {
        "inputs": _digest(os.path.join(APP, "requirements.txt"),
                          os.path.join(APP, "provision_runtime.py"),
                          os.path.abspath(__file__)),
        "vendor": vendor,
        "python": platform.python_version(),
        "offline": bool(offline),
        "bundle_sha256": _sha256_file(bundle_path) if os.path.isfile(bundle_path) else None,
    }
    if offline and not wheelhouse:
        raise SystemExit("[portable] --offline needs portable/wheels (run --build-bundle "
                         "on a connected machine first)")
    if offline:
        info = bundle_info()
        if info is not None:
            # Validate the on-disk wheelhouse even when the dependency stamp
            # matches; the bundle manifest does not change when a wheel is
            # added or modified after installation.
            _verify_bundle_files(info, prefix="wheels/")
            _verify_offline_wheels(info)
    try:
        with open(STAMP, "r", encoding="utf-8") as handle:
            if json.load(handle) == key and not force:
                log("dependencies up to date (%s runtime)" % vendor)
                return
    except (OSError, ValueError):
        pass

    _require_disk_space(vendor)
    log("installing dependencies for a %s machine%s" %
        (vendor, " from the offline wheelhouse" if offline else ""))
    extra = {}
    if wheelhouse:
        extra["ROOP_WHEELHOUSE"] = wheelhouse
    if offline:
        extra["ROOP_OFFLINE"] = "1"
    env = child_env(extra)
    source = (["--no-index"] if offline else []) + (["--find-links", wheelhouse] if wheelhouse else [])
    uv_pip = [uv_exe(), "pip", "install", "--python", sys.executable]

    # The same steps as install.js, in the same order.
    run(uv_pip + ["-r", os.path.join(APP, "requirements.txt")] + source, env=env)
    run([sys.executable, os.path.join(APP, "provision_runtime.py")], cwd=APP, env=env)
    run(uv_pip + [NUMPY_PIN] + source, env=env)
    run(uv_pip + ["--no-deps"] + SAM2_PACKAGES + source, env=env)
    run(uv_pip + ["--no-deps", TAPNET_WHEEL if offline else TAPNET_URL] + source, env=env)
    run(uv_pip + ["--no-deps", ONNXCONVERTER_PIN] + source, env=env)
    # The manifest goes under runtime/, not app/.runtime-verification.json:
    # that one belongs to the Pinokio install (install.js / update.js).
    run([sys.executable, "verify_ort.py", "--manifest-out",
         os.path.join(RT, "runtime-verification.json"), "--require-extras"],
        cwd=APP, env=env)

    os.makedirs(RT, exist_ok=True)
    with open(STAMP, "w", encoding="utf-8") as handle:
        json.dump(key, handle, indent=1)


# ── FFmpeg ──────────────────────────────────────────────────────────────────

def _ffmpeg_urls() -> list:
    override = os.environ.get("ROOP_FFMPEG_URL")
    return [override] if override else FFMPEG_URLS.get(platform.system(), [])


def _vendored(url: str) -> str:
    return os.path.join(VENDOR, url.rstrip("/").rsplit("/", 1)[-1])


def _ffmpeg_sha256() -> str:
    return (os.environ.get("ROOP_FFMPEG_SHA256") or "").strip().lower()


def _expected_ffmpeg_sha256(url: str) -> str:
    """The built-in pin for a built-in URL; the caller's ROOP_FFMPEG_SHA256 for a ROOP_FFMPEG_URL override."""
    if (os.environ.get("ROOP_FFMPEG_URL") or "").strip():
        return _ffmpeg_sha256()
    return _FFMPEG_PINNED_SHA256.get(url, "")


def _download(url: str, dest: str, expected_sha256: str | None = None) -> None:
    log("downloading " + url)
    tmp = dest + ".part"
    request = urllib.request.Request(url, headers={"User-Agent": "roop-ultimate-portable"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done, last = 0, 0.0
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
                done += len(block)
                if time.monotonic() - last > 2 and total:
                    last = time.monotonic()
                    log("  %.0f / %.0f MB" % (done / 2 ** 20, total / 2 ** 20))
        _verify_sha256(tmp, expected_sha256)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    os.replace(tmp, dest)


def _archive_member_parts(name: str) -> list[str]:
    normalized = name.replace("\\", "/")
    clean = normalized[:-1] if normalized.endswith("/") else normalized
    parts = clean.split("/")
    if (not clean or normalized.startswith("/") or ntpath.splitdrive(normalized)[0]
            or any(part in ("", ".", "..") for part in parts)):
        raise RuntimeError("unsafe binary archive member path: %r" % name)
    return parts


def _copy_binary_member(source, target: str, declared_size: int) -> None:
    if declared_size < 0 or declared_size > _MAX_FFMPEG_BINARY_BYTES:
        raise RuntimeError("FFmpeg binary member exceeds the size limit: " + os.path.basename(target))
    fd, tmp = tempfile.mkstemp(prefix="." + os.path.basename(target) + ".", suffix=".part", dir=FFMPEG_DIR)
    try:
        copied = 0
        with os.fdopen(fd, "wb") as output:
            while True:
                block = source.read(min(1 << 20, _MAX_FFMPEG_BINARY_BYTES + 1 - copied))
                if not block:
                    break
                copied += len(block)
                if copied > _MAX_FFMPEG_BINARY_BYTES:
                    raise RuntimeError("FFmpeg binary member exceeds the size limit: " + os.path.basename(target))
                output.write(block)
        if copied != declared_size:
            raise RuntimeError("FFmpeg binary member size mismatch: " + os.path.basename(target))
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _extract_binaries(archive: str, names: tuple) -> list:
    """Copy bounded, regular ffmpeg/ffprobe members into FFMPEG_DIR."""
    os.makedirs(FFMPEG_DIR, exist_ok=True)
    found = []
    found_names = set()
    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                parts = _archive_member_parts(info.filename)
                base = parts[-1]
                if base not in names:
                    continue
                mode = (info.external_attr >> 16) & 0xFFFF
                kind = stat.S_IFMT(mode)
                dos_attrs = info.external_attr & 0xFFFF
                if (info.is_dir() or kind not in (0, stat.S_IFREG)
                        or dos_attrs & (0x0010 | 0x0400)):
                    raise RuntimeError("FFmpeg archive member is not a regular file: " + info.filename)
                if base in found_names:
                    raise RuntimeError("FFmpeg archive contains duplicate binary: " + base)
                target = os.path.join(FFMPEG_DIR, base)
                with zf.open(info) as src:
                    _copy_binary_member(src, target, info.file_size)
                found.append(target)
                found_names.add(base)
    else:
        with tarfile.open(archive, "r:*") as tf:
            for member in tf:
                parts = _archive_member_parts(member.name)
                base = parts[-1]
                if base not in names:
                    continue
                if not member.isfile():
                    raise RuntimeError("FFmpeg archive member is not a regular file: " + member.name)
                if base in found_names:
                    raise RuntimeError("FFmpeg archive contains duplicate binary: " + base)
                target = os.path.join(FFMPEG_DIR, base)
                src = tf.extractfile(member)
                if src is None:
                    raise RuntimeError("could not read FFmpeg archive member: " + member.name)
                with src:
                    _copy_binary_member(src, target, member.size)
                found.append(target)
                found_names.add(base)
    for path in found:
        if not IS_WIN:
            os.chmod(path, 0o755)
    return found


def _tool_starts(path: str) -> bool:
    if not os.path.isfile(path):
        return False
    try:
        return subprocess.run([path, "-version"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _smoke_ffmpeg(binary: str) -> None:
    """Encode and decode one second of H.264, the app's default output codec."""
    with tempfile.TemporaryDirectory() as folder:
        clip = os.path.join(folder, "smoke.mp4")
        for command in (
                [binary, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=5:duration=1",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", clip],
                [binary, "-v", "error", "-xerror", "-i", clip, "-f", "null", "-"]):
            out = subprocess.run(command, capture_output=True, text=True, timeout=60)
            if out.returncode != 0:
                raise SystemExit("[portable] ffmpeg failed its H.264 encode/decode check: %s"
                                 % (out.stderr.strip()[-300:] or out.returncode))


def ensure_ffmpeg(*, offline: bool) -> str:
    override = (os.environ.get("ROOP_FFMPEG_URL") or "").strip()
    expected_sha256 = _ffmpeg_sha256()
    if override and not expected_sha256:
        raise SystemExit("[portable] ROOP_FFMPEG_URL override requires ROOP_FFMPEG_SHA256")
    binary = os.path.join(FFMPEG_DIR, "ffmpeg" + EXE)
    # Ready means both tools exist and start; a half-extracted pair is extracted again.
    if all(_tool_starts(os.path.join(FFMPEG_DIR, name + EXE)) for name in ("ffmpeg", "ffprobe")):
        return binary
    info = bundle_info() if offline else None
    bundle_hashes = info.get("files_sha256") if isinstance(info, dict) else None
    names = ("ffmpeg" + EXE, "ffprobe" + EXE)
    for url in _ffmpeg_urls():
        expected_sha256 = _expected_ffmpeg_sha256(url)
        if expected_sha256 and "/download/latest/" in url:
            raise RuntimeError(
                "refusing floating 'latest' FFmpeg URL with ROOP_FFMPEG_SHA256 set: " + url
            )
        archive = _vendored(url)
        if not os.path.isfile(archive):
            if offline:
                raise SystemExit("[portable] --offline: %s is not in portable/vendor" %
                                 os.path.basename(archive))
            os.makedirs(VENDOR, exist_ok=True)
            _download(url, archive, expected_sha256=expected_sha256 or None)
        else:
            _verify_sha256(archive, expected_sha256 or None)
            if isinstance(bundle_hashes, dict):
                rel = "vendor/" + os.path.basename(archive)
                if rel in bundle_hashes:
                    _verify_sha256(archive, bundle_hashes[rel])
        _extract_binaries(archive, names)
    for name in names:
        if not _tool_starts(os.path.join(FFMPEG_DIR, name)):
            raise SystemExit("[portable] %s is missing or does not start after extraction" % name)
    _smoke_ffmpeg(binary)
    out = subprocess.run([binary, "-hide_banner", "-encoders"], capture_output=True, text=True)
    nvenc = sorted({w for w in out.stdout.split() if w.endswith("_nvenc")})
    log("ffmpeg ready at %s (NVENC encoders: %s)" % (binary, ", ".join(nvenc) or "none"))
    return binary


# ── UI build and config ─────────────────────────────────────────────────────

def ensure_ui(*, offline: bool = False) -> None:
    info = bundle_info() if offline else None
    if isinstance(info, dict) and isinstance(info.get("files_sha256"), dict):
        if not any(str(rel).startswith("ui/") for rel in info["files_sha256"]):
            raise SystemExit("[portable] --offline: the bundle does not inventory the built UI; "
                             "run --build-bundle again")
        _verify_bundle_files(info, prefix="ui/")
    if os.path.isfile(os.path.join(UI_V2, "dist", "index.html")):
        return
    if offline:
        raise SystemExit(
            "[portable] --offline: react-ui-v2/dist/index.html is missing. "
            "Portable bundles ship the built UI: run --build-bundle on a machine "
            "with Node.js.")
    npm = shutil.which("npm")
    if not npm:
        raise SystemExit(
            "[portable] react-ui-v2/dist is missing and npm is not available to build it. "
            "Portable bundles ship the built UI: run --build-bundle on a machine with "
            "Node.js, or install Node.js 20+ and run again.")
    run([npm, "ci", "--no-audit", "--no-fund"], cwd=UI_V2)
    run([npm, "run", "build"], cwd=UI_V2)


def ensure_config() -> None:
    config = os.path.join(APP, "config.yaml")
    default = os.path.join(APP, "default_config.yaml")
    if not os.path.exists(config) and os.path.exists(default):
        shutil.copyfile(default, config)
        log("seeded app/config.yaml from default_config.yaml")


# ── bundle ──────────────────────────────────────────────────────────────────

UV_VERSION = "0.8.22"
# SHA-256 of each astral-sh/uv release archive; run.bat and run.sh carry the same values (test_p1c_offline_bootstrap checks they agree).
UV_SHA256 = {
    "uv-x86_64-pc-windows-msvc.zip":
        "5049375aa2a5162f132b2c1cb992e25d42d47d934cab8c174dbe6f60973dcc12",
    "uv-aarch64-pc-windows-msvc.zip":
        "dbb3a5bd06d20c9ab8bb9a79c7c4fb5832ca1c7ba5f231a020bc92e5a3c6dcf4",
    "uv-x86_64-unknown-linux-gnu.tar.gz":
        "741ff1f5742c5a4a25d2f829e8395355e43f7a5ae2ebc6368e9ae2df0efb69cf",
    "uv-aarch64-unknown-linux-gnu.tar.gz":
        "726b72a137fda33565143325f7d31c42cd30ff9ccdf067e00d124d37b4081cb2",
    "uv-x86_64-apple-darwin.tar.gz":
        "76638fdcfa91357858771551a1c88de1f7c3b270b33ab1866f8a0618d9e442d8",
    "uv-aarch64-apple-darwin.tar.gz":
        "3f61099e261e449527141dbf125629fab33ad696468c8c90cebbac40185a306c",
}


def _uv_archive_name() -> str:
    machine = platform.machine().lower()
    arch = "aarch64" if machine in ("arm64", "aarch64") else "x86_64"
    system = platform.system()
    if system == "Windows":
        return "uv-%s-pc-windows-msvc.zip" % arch
    if system == "Darwin":
        return "uv-%s-apple-darwin.tar.gz" % arch
    return "uv-%s-unknown-linux-gnu.tar.gz" % arch


_VERSION_OPERATORS = ("==", "<", ">", "!", "~")


def _wheel_command(group: dict, pip_wheel: list) -> list:
    """pip wheel argv for one provisioning group (URL requirements excluded)."""
    command = list(pip_wheel)
    if group.get("index_url"):
        command += ["--index-url", group["index_url"]]
        # A no_deps group names only packages its own index carries (torch pins,
        # xformers); PyPI would add same-named rivals, so it is left out there.
        # Groups that resolve dependencies keep PyPI for those dependencies.
        if not group.get("no_deps"):
            command += ["--extra-index-url", "https://pypi.org/simple"]
    if group.get("extra_index_url"):
        command += ["--extra-index-url", group["extra_index_url"]]
    if group.get("no_deps"):
        command.append("--no-deps")
    command += [p for p in group["packages"] if "://" not in p]
    return command


def _constraint_lines(groups: list) -> list:
    """Every versioned (exact or range) requirement of every group, as constraints."""
    return [p for group in groups for p in group["packages"]
            if "://" not in p and any(op in p for op in _VERSION_OPERATORS)]


def build_bundle() -> None:
    """Fill portable/wheels and portable/vendor for an offline install."""
    os.makedirs(WHEELS, exist_ok=True)
    os.makedirs(VENDOR, exist_ok=True)
    uv_version = UV_VERSION
    uv_archive = os.path.join(VENDOR, _uv_archive_name())
    if not os.path.isfile(uv_archive):
        _download("https://github.com/astral-sh/uv/releases/download/%s/%s"
                  % (uv_version, os.path.basename(uv_archive)), uv_archive,
                  expected_sha256=UV_SHA256[os.path.basename(uv_archive)])
    else:
        _verify_sha256(uv_archive, UV_SHA256[os.path.basename(uv_archive)])
    for url in _ffmpeg_urls():
        ffmpeg_sha = _expected_ffmpeg_sha256(url)
        if ffmpeg_sha and "/download/latest/" in url:
            raise RuntimeError(
                "refusing floating 'latest' FFmpeg URL with ROOP_FFMPEG_SHA256 set: " + url
            )
        archive = _vendored(url)
        if not os.path.isfile(archive):
            _download(url, archive, expected_sha256=ffmpeg_sha or None)
        else:
            _verify_sha256(archive, ffmpeg_sha or None)

    # Ask provisioning which wheels THIS machine needs, without installing.
    record = os.path.join(RT, "provision-record.json")
    if os.path.exists(record):
        os.remove(record)
    run([sys.executable, os.path.join(APP, "provision_runtime.py")], cwd=APP,
        env=child_env({"ROOP_PROVISION_RECORD": record}))
    with open(record, "r", encoding="utf-8") as handle:
        groups = json.load(handle)

    env = child_env()
    run([uv_exe(), "pip", "install", "--python", sys.executable, "pip"], env=env)
    pip_wheel = [sys.executable, "-m", "pip", "wheel", "--wheel-dir", WHEELS]
    for group in groups:
        command = _wheel_command(group, pip_wheel)
        urls = [p for p in group["packages"] if "://" in p]
        run(command + urls, env=env)
    # requirements.txt LAST, constrained to the provisioning pins and able to
    # see the wheels already fetched: timm depends on torch, and unconstrained
    # it would add PyPI's newest (CPU on Windows) torch to the bundle. With
    # torch==2.7.0 pinned, the local 2.7.0+cu128 wheel outranks PyPI's 2.7.0.
    constraints = os.path.join(RT, "bundle-constraints.txt")
    with open(constraints, "w", encoding="utf-8") as handle:
        handle.writelines(line + "\n" for line in _constraint_lines(groups))
    run(pip_wheel + ["--find-links", WHEELS, "-c", constraints,
                     "-r", os.path.join(APP, "requirements.txt"), NUMPY_PIN], env=env)
    run(pip_wheel + ["--no-deps"] + SAM2_PACKAGES, env=env)
    run(pip_wheel + ["--no-deps", TAPNET_URL], env=env)
    run(pip_wheel + ["--no-deps", ONNXCONVERTER_PIN], env=env)

    ensure_ui()
    info = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "system": platform.system(), "machine": platform.machine(),
        "python": platform.python_version(), "vendor": hardware_vendor(),
        "wheels": len([f for f in os.listdir(WHEELS) if f.endswith(".whl")]),
        "files_sha256": _bundle_files_sha256(),
    }
    with open(os.path.join(WHEELS, "bundle.json"), "w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=1)
    log("bundle ready: %(wheels)d wheels for %(system)s/%(vendor)s" % info)
    log("ship the repository folder with portable/wheels, portable/vendor and "
        "portable/runtime/python (NOT portable/runtime/venv or uv-cache)")


# ── launch ──────────────────────────────────────────────────────────────────

def _free_port(start: int = 8001) -> int:
    for port in range(start, start + 200):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("[portable] no free port in %d-%d" % (start, start + 199))


def _open_when_ready(url: str, child: subprocess.Popen) -> None:
    probe = url + "/api/models/integrity"
    while child.poll() is None:
        try:
            with urllib.request.urlopen(probe, timeout=2) as response:
                if response.status == 200:
                    log("opening " + url)
                    webbrowser.open(url)
                    return
        except OSError:
            pass
        time.sleep(0.5)


def launch(forward: list, *, open_browser: bool) -> int:
    port = int(os.environ.get("ROOP_API_PORT") or _free_port())
    env = child_env({
        "ROOP_API_PORT": str(port),
        "ROOP_GRADIO_PORT": str(port + 1),
        "ROOP_REACT_CLIENT": "1",
        "NO_ALBUMENTATIONS_UPDATE": "1",
        "ROOP_TEMPORAL_STEP": "1",
        "PYTHONUNBUFFERED": "1",
    })
    command = [sys.executable, "run.py", "--ui", "react"] + forward
    log("$ " + " ".join(command))
    child = subprocess.Popen(command, cwd=APP, env=env)
    headless = any(a in forward for a in ("--benchmark", "--diagnose-runtime"))
    if open_browser and not headless:
        threading.Thread(target=_open_when_ready,
                         args=("http://127.0.0.1:%d" % port, child), daemon=True).start()
    try:
        return child.wait()
    except KeyboardInterrupt:
        child.terminate()
        return child.wait()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="run", description="Roop Ultimate portable launcher. Unrecognised "
        "arguments are passed to app/run.py (e.g. --benchmark --benchmark-mode regression).")
    parser.add_argument("--setup-only", action="store_true", help="install/verify, then exit")
    parser.add_argument("--reinstall", action="store_true", help="reinstall dependencies")
    parser.add_argument("--offline", action="store_true",
                        help="never touch the network (default when portable/wheels is a bundle)")
    parser.add_argument("--online", action="store_true", help="ignore a bundle's offline default")
    parser.add_argument("--build-bundle", action="store_true",
                        help="download wheels, uv and FFmpeg for an offline copy of this folder")
    parser.add_argument("--no-browser", action="store_true")
    args, forward = parser.parse_known_args(argv)
    if forward[:1] == ["--"]:
        forward = forward[1:]

    if sys.version_info[:2] != (3, 10):
        log("warning: expected CPython 3.10, running %s" % platform.python_version())
    if args.build_bundle:
        build_bundle()
        return 0
    info = bundle_info()
    offline = args.offline or (info is not None and not args.online)
    if offline and info is not None:
        _validate_bundle_host(info)
    install_dependencies(offline=offline, force=args.reinstall)
    ensure_ffmpeg(offline=offline)
    ensure_ui(offline=offline)
    ensure_config()
    if args.setup_only:
        log("setup complete")
        return 0
    if offline:
        os.environ["ROOP_OFFLINE"] = "1"  # run.py refuses non-loopback access
    return launch(forward, open_browser=not args.no_browser)


if __name__ == "__main__":
    sys.exit(main())
