"""The audio of a clip or a dub track as a WAV the browser can seek, for auditioning sync before a render.

A browser does not play every container / codec a target can use (MKV, AC-3), so the audio is decoded once by
ffmpeg to 16-bit mono PCM and cached under the upload folder, keyed by the source's path, size and mtime.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import threading
from typing import Optional

from roop.ffmpeg_path import ffmpeg_binary

SAMPLE_RATE = 22050
#: Decoded tracks kept on disk (about 160 MB per hour each).
MAX_CACHED = 4
_lock = threading.Lock()


def _key(source: str) -> str:
    st = os.stat(source)
    text = f"{os.path.abspath(source)}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def _prune(cache_dir: str, keep: str) -> None:
    files = sorted((os.path.join(cache_dir, n) for n in os.listdir(cache_dir) if n.endswith(".wav")),
                   key=os.path.getmtime, reverse=True)
    for path in files[MAX_CACHED:]:
        if path == keep:
            continue
        try:
            os.remove(path)
        except OSError as exc:  # still being served: the next extraction tries again
            from roop.degrade import swallowed
            swallowed("roop/audition.py:_prune", exc, "cached audition track kept")


def audition_wav(source: str, cache_dir: str) -> Optional[str]:
    """Path of `source`'s audio as a WAV; None when it has no audio track. Raises when ffmpeg fails otherwise."""
    with _lock:
        os.makedirs(cache_dir, exist_ok=True)
        out = os.path.join(cache_dir, f"{_key(source)}.wav")
        if os.path.isfile(out):
            return out
        part = out + ".part"
        cmd = [ffmpeg_binary(), "-v", "error", "-nostdin", "-y", "-i", source, "-map", "0:a:0?", "-vn",
               "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-f", "wav", part]
        done = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=900)
        silent = "does not contain any stream" in (done.stderr or "")
        if done.returncode != 0 or not os.path.isfile(part) or os.path.getsize(part) <= 44:
            if os.path.isfile(part):
                os.remove(part)
            if silent or done.returncode == 0:
                return None
            raise RuntimeError(f"ffmpeg could not decode the audio: {(done.stderr or '').strip()[-300:]}")
        os.replace(part, out)
        _prune(cache_dir, out)
        return out
