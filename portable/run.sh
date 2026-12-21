#!/bin/sh
# Roop Ultimate -- zero-install launcher for Linux and macOS.
#
# Needs no system Python, Conda or Pinokio. Everything lives under
# portable/runtime/: a standalone uv binary, a uv-managed CPython 3.10 and a
# venv built from it. See portable/README.md.
#
#   ./run.sh                                  start the React UI
#   ./run.sh --benchmark --benchmark-mode regression
#   ./run.sh --setup-only | --reinstall | --offline | --build-bundle
set -eu

PORTABLE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
RT="$PORTABLE/runtime"
UV_VERSION=0.8.22

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)             TRIPLE=x86_64-unknown-linux-gnu ;;
  Linux-aarch64|Linux-arm64) TRIPLE=aarch64-unknown-linux-gnu ;;
  Darwin-arm64)             TRIPLE=aarch64-apple-darwin ;;
  Darwin-x86_64)            TRIPLE=x86_64-apple-darwin ;;
  *) echo "[portable] unsupported platform: $(uname -s) $(uname -m)" >&2; exit 1 ;;
esac
# SHA-256 of the archive for this platform (astral-sh/uv release $UV_VERSION), checked before it is unpacked.
case "$TRIPLE" in
  x86_64-unknown-linux-gnu) UV_SHA256=741ff1f5742c5a4a25d2f829e8395355e43f7a5ae2ebc6368e9ae2df0efb69cf ;;
  aarch64-unknown-linux-gnu) UV_SHA256=726b72a137fda33565143325f7d31c42cd30ff9ccdf067e00d124d37b4081cb2 ;;
  aarch64-apple-darwin) UV_SHA256=3f61099e261e449527141dbf125629fab33ad696468c8c90cebbac40185a306c ;;
  x86_64-apple-darwin) UV_SHA256=76638fdcfa91357858771551a1c88de1f7c3b270b33ab1866f8a0618d9e442d8 ;;
  *) echo "[portable] no uv digest for $TRIPLE" >&2; exit 1 ;;
esac
UV_ARCHIVE="uv-$TRIPLE.tar.gz"
UV_DIR="$RT/uv"
UV_EXE="$UV_DIR/uv"

# Keep uv and Python inside the portable tree and away from any system Python.
export UV_PYTHON_INSTALL_DIR="$RT/python"
export UV_PYTHON_PREFERENCE=only-managed
export UV_NO_CONFIG=1
export UV_CACHE_DIR="${UV_CACHE_DIR:-$RT/uv-cache}"
export PYTHONNOUSERSITE=1
export PYTHONUTF8=1
export ROOP_PORTABLE_UV="$UV_EXE"

verify_uv() {
  if command -v sha256sum >/dev/null 2>&1; then actual=$(sha256sum "$1" | cut -d" " -f1)
  else actual=$(shasum -a 256 "$1" | cut -d" " -f1); fi
  if [ "$actual" != "$UV_SHA256" ]; then
    echo "[portable] SHA-256 mismatch for $(basename "$1"): expected $UV_SHA256, got $actual" >&2
    rm -f "$UV_DIR/$UV_ARCHIVE"; exit 1
  fi
}

fetch() {
  if command -v curl >/dev/null 2>&1; then curl -fL --retry 3 -o "$2" "$1"
  else wget -O "$2" "$1"; fi
}

# A bundle means offline unless --online, matching bootstrap.py, so no step before it goes online.
IS_OFFLINE=0
if [ -f "$PORTABLE/wheels/bundle.json" ]; then IS_OFFLINE=1; fi
for _arg in "$@"; do
  if [ "$_arg" = "--online" ]; then IS_OFFLINE=0; fi
done
for _arg in "$@"; do
  if [ "$_arg" = "--offline" ]; then IS_OFFLINE=1; fi
done

if [ ! -x "$UV_EXE" ]; then
  mkdir -p "$UV_DIR"
  if [ -f "$PORTABLE/vendor/$UV_ARCHIVE" ]; then
    echo "[portable] unpacking bundled uv $UV_VERSION"
    verify_uv "$PORTABLE/vendor/$UV_ARCHIVE"
    tar -xzf "$PORTABLE/vendor/$UV_ARCHIVE" -C "$UV_DIR" --strip-components=1
  else
    if [ "$IS_OFFLINE" = "1" ]; then
      echo "[portable] offline mode: bundled uv $UV_ARCHIVE not found in portable/vendor/" >&2
      exit 1
    fi
    echo "[portable] downloading uv $UV_VERSION"
    fetch "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$UV_ARCHIVE" "$UV_DIR/$UV_ARCHIVE"
    verify_uv "$UV_DIR/$UV_ARCHIVE"
    tar -xzf "$UV_DIR/$UV_ARCHIVE" -C "$UV_DIR" --strip-components=1
    rm -f "$UV_DIR/$UV_ARCHIVE"
  fi
fi

if [ ! -x "$RT/venv/bin/python" ]; then
  echo "[portable] creating the Python 3.10 environment"
  if [ "$IS_OFFLINE" = "1" ]; then
    "$UV_EXE" venv "$RT/venv" --python 3.10 --offline --no-python-downloads
  else
    "$UV_EXE" venv "$RT/venv" --python 3.10
  fi
fi

exec "$RT/venv/bin/python" "$PORTABLE/bootstrap.py" "$@"
