"""P6D: exact rational PTS rescale, audio sample-count check, display metadata check, export receipt schema.

Pure stdlib (Fraction only); no nominal FPS is used.  Tie policy is explicit: 'half_even' (default,
Python's Fraction rounding) or 'half_up' (toward +infinity for non-negative PTS).
"""
from __future__ import annotations

import re
from fractions import Fraction
from math import floor

TIE_POLICIES = ("half_even", "half_up")
RECEIPT_SCHEMA_VERSION = 1
RECEIPT_FIELDS = ("schema_version", "output_sha256", "frames", "timebase", "audio_samples",
                  "rotation", "sample_aspect_ratio", "color")
COLOR_FIELDS = ("matrix", "primaries", "transfer", "range")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _exact_int(v, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"{name} must be an int")
    return v


def _exact_frac(v, name: str) -> Fraction:
    if isinstance(v, bool) or not isinstance(v, (int, Fraction)):
        raise ValueError(f"{name} must be an int or Fraction (floats refused)")
    f = Fraction(v)
    if f <= 0:
        raise ValueError(f"{name} must be positive")
    return f


def rescale_pts(pts: int, src_tb, dst_tb, tie: str = "half_even") -> int:
    """pts (in src_tb units) -> integer pts in dst_tb units, rounded by the explicit tie policy."""
    pts = _exact_int(pts, "pts")
    if pts < 0:
        raise ValueError("pts must be non-negative")
    if tie not in TIE_POLICIES:
        raise ValueError(f"unknown tie policy {tie!r}")
    x = pts * _exact_frac(src_tb, "src_tb") / _exact_frac(dst_tb, "dst_tb")
    return round(x) if tie == "half_even" else floor(x + Fraction(1, 2))


def rescale_all(pts_list, src_tb, dst_tb, tie: str = "half_even") -> list:
    """Rescale a sequence; a collision in the target timescale is refused, never silently dropped."""
    out = [rescale_pts(p, src_tb, dst_tb, tie) for p in pts_list]
    if len(set(out)) != len(out):
        raise ValueError("PTS collision in target timebase; choose a finer dst_tb")
    return out


def audio_samples_ok(actual, duration, sample_rate, priming=0, trim=0) -> bool:
    """True iff actual sample count equals the exact expected count duration*fs - priming - trim."""
    actual = _exact_int(actual, "actual")
    fs = _exact_int(sample_rate, "sample_rate")
    if fs <= 0 or actual < 0:
        raise ValueError("sample_rate must be positive and actual non-negative")
    expected = _exact_frac(duration, "duration") * fs - _exact_int(priming, "priming") - _exact_int(trim, "trim")
    return expected.denominator == 1 and actual == expected


def display_metadata(stream: dict):
    """From an ffprobe video stream: (rotation_degrees, sample_aspect_ratio, problems).

    Rotation comes from a Display Matrix side-data entry or the legacy 'rotate' tag and must be a multiple
    of 90. Missing or 'N/A' SAR is treated as 1:1; a malformed SAR is a problem.
    """
    if not isinstance(stream, dict):
        raise ValueError("stream must be a dict")
    problems = []
    raw = None
    for sd in stream.get("side_data_list") or []:
        if isinstance(sd, dict) and sd.get("side_data_type") == "Display Matrix" and "rotation" in sd:
            raw = sd["rotation"]
    if raw is None:
        raw = (stream.get("tags") or {}).get("rotate", 0)
    try:
        rotation = int(raw) % 360
    except (TypeError, ValueError):
        return 0, "1:1", ["rotation is not an integer"]
    if rotation % 90:
        problems.append(f"rotation {rotation} is not a multiple of 90")
    sar = stream.get("sample_aspect_ratio") or "1:1"
    if sar == "N/A":
        sar = "1:1"
    m = re.fullmatch(r"(\d+):(\d+)", sar)
    if not m or int(m.group(1)) <= 0 or int(m.group(2)) <= 0:
        problems.append(f"sample_aspect_ratio {sar!r} is malformed")
    return rotation, sar, problems


def validate_export_receipt(receipt: dict) -> list:
    """Problems with an export receipt; empty list means it matches the schema."""
    if not isinstance(receipt, dict):
        return ["receipt must be a dict"]
    problems = [f"missing field {k}" for k in RECEIPT_FIELDS if k not in receipt]
    if problems:
        return problems
    if receipt["schema_version"] != RECEIPT_SCHEMA_VERSION:
        problems.append("unsupported schema_version")
    if not isinstance(receipt["output_sha256"], str) or not _SHA256.match(receipt["output_sha256"]):
        problems.append("output_sha256 is not lowercase sha256 hex")
    frames = receipt["frames"]
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        problems.append("frames must be a positive int")
    tb = receipt["timebase"]
    m = re.fullmatch(r"(\d+)/(\d+)", tb) if isinstance(tb, str) else None
    if not m or int(m.group(1)) <= 0 or int(m.group(2)) <= 0:
        problems.append("timebase must be 'num/den' with positive parts")
    audio = receipt["audio_samples"]
    if audio is not None and (isinstance(audio, bool) or not isinstance(audio, int) or audio < 0):
        problems.append("audio_samples must be null or a non-negative int")
    if receipt["rotation"] not in (0, 90, 180, 270):
        problems.append("rotation must be one of 0, 90, 180, 270")
    if not isinstance(receipt["sample_aspect_ratio"], str) or \
            not re.fullmatch(r"\d+:\d+", receipt["sample_aspect_ratio"]):
        problems.append("sample_aspect_ratio must be 'n:m'")
    color = receipt["color"]
    if not isinstance(color, dict) or any(k not in color for k in COLOR_FIELDS):
        problems.append("color must carry matrix, primaries, transfer and range")
    return problems
