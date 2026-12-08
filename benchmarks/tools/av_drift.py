"""av_drift.py <output.mp4> <audio source> [--start-s S] [--window-s W] [--json OUT]

Decode-level A/V check of a muxed render: where does the output's audio sit against the source audio it was cut from?

`finalize_output.verify_output` reads container headers (stream start times, edit lists). That cannot see an audio
track that starts on time but carries the WRONG samples (a packet-aligned cut, an edit list dropped by a later remux).
This tool decodes both and cross-correlates them:

  * head: the output's first W seconds of audio against the source around `start_s` (the trim point),
  * mid: the W seconds around the middle of the video, the same way,
  * tail: the output's last W seconds against the source around `start_s + (video_duration - W)`.

A score near 0 at one point means silence there (nothing to correlate), not drift: read the other points.

drift_ms > 0 means the output's audio plays source content EARLY (content from later in the source is heard at a
given video time); < 0 means late. 0.0 at head and tail = sample-exact and no drift across the file. The video's own
start is read from the container (`start_time`); audio and video starting together is `finalize_output`'s check.

The source audio must not be periodic over +-0.5 s (a pure sine correlates at every period); real speech/music and
seeded noise are fine. Needs ffmpeg/ffprobe on PATH, or FFMPEG / FFPROBE in the environment.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE", "ffprobe")
RATE = 48000
SEARCH_S = 0.5


def _pcm(path, start=None, duration=None, output_seek=True):
    cmd = [FFMPEG, "-v", "error", "-nostdin"]
    if start is not None and not output_seek:
        cmd += ["-ss", f"{start:.6f}"]
    cmd += ["-i", path, "-map", "0:a:0", "-vn"]
    if start is not None and output_seek:
        cmd += ["-ss", f"{start:.6f}"]          # decode-exact seek
    if duration is not None:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += ["-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)


def _video_duration(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration",
                          "-of", "default=nw=1:nk=1", path], capture_output=True, text=True, check=True).stdout
    return float(out.strip().splitlines()[0])


def _lag(needle, haystack):
    """Offset k (samples) maximising the normalised correlation of needle with haystack[k:k+len(needle)]."""
    n, m = len(needle), len(haystack)
    if n == 0 or m < n:
        return None, 0.0
    size = 1 << int(np.ceil(np.log2(n + m)))
    corr = np.fft.irfft(np.fft.rfft(haystack, size) * np.conj(np.fft.rfft(needle, size)), size)[: m - n + 1]
    energy = np.convolve(haystack ** 2, np.ones(n), mode="valid")
    norm = corr / np.sqrt(np.maximum(energy, 1e-12) * max(float(np.dot(needle, needle)), 1e-12))
    k = int(np.argmax(norm))
    return k, float(norm[k])


def measure(output, source, start_s=0.0, window_s=4.0):
    video_s = _video_duration(output)
    out_audio = _pcm(output)
    w = int(window_s * RATE)
    result = {"output": output, "source": source, "start_s": start_s, "video_s": video_s,
              "output_audio_s": round(len(out_audio) / RATE, 4)}
    # score ~0 at a point = silence there (nothing to correlate): read the other points.
    for name, out_from in (("head", 0.0), ("mid", max(0.0, video_s / 2 - window_s / 2)),
                           ("tail", max(0.0, video_s - window_s))):
        needle = out_audio[int(out_from * RATE): int(out_from * RATE) + w]
        src_from = start_s + out_from - SEARCH_S
        pad = SEARCH_S if src_from >= 0 else SEARCH_S + src_from
        hay = _pcm(source, max(0.0, src_from), window_s + 2 * SEARCH_S)
        k, score = _lag(needle, hay)
        if k is None:
            result[name] = {"drift_ms": None, "score": 0.0}
            continue
        drift_ms = (k - pad * RATE) / RATE * 1000.0
        result[name] = {"drift_ms": round(drift_ms, 3), "drift_samples": int(round(k - pad * RATE)),
                        "score": round(score, 5)}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output")
    ap.add_argument("source")
    ap.add_argument("--start-s", type=float, default=0.0, help="source time of the output's first frame (trim point)")
    ap.add_argument("--window-s", type=float, default=4.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    r = measure(a.output, a.source, a.start_s, a.window_s)
    print(json.dumps(r, indent=1))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(r, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
