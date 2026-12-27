"""Terminal Processing Dashboard & structured logger (workstation overhaul, Stage 9).

WHAT IT REPLACES. A render used to talk to the terminal through four unrelated voices: `[Pipeline] === Stage n ===`
prints, one `ChunkedProgress` line per bar every 500 ms (a median of one per frame when anything else printed), the
`[Runtime]` banner, and `_prof_report`. None said what the job WAS (which identity, which models, which card), none
showed the four phases of a render side by side, and the per-operation timings lived only in the web HUD.

WHAT IT IS. One module with three layers, each testable without a terminal or a GPU:

  1. DATA   `TerminalProgressManager.snapshot()` - ONE JSON-safe dict (schema 1). The terminal paints from it and
            `api._telemetry_snapshot` copies it into `/ws/telemetry` (`dashboard`) and `GET /api/v1/pipeline/dashboard`,
            so the React `#/processing` screen and the console show the same numbers by construction: they are the
            same rounded values, not two computations that agree today.
  2. RENDER pure functions (`compose_live_lines` for the panel, `render_log_lines` for logs).
  3. OUTPUT `_LiveTerminal` (TTY: a redrawn block under the scrolling output, with stdout/stderr proxied so a stray
            `print` lands ABOVE the block instead of inside it) or plain line-buffered logs (pipe / CI / pytest).

WHAT THE SCREEN SHOWS (2026-12-26). The panel, and above it only what the user has to know: errors, warnings and frames
left unswapped (`_SHOW` minus `_HIDE`), the same message at most three times. Everything a render prints is in `DETAILS_LOG`
(`logs/render_details.log`); `[D]` shows it on the screen too, with the technical lines. Without that file nothing is hidden.

SOURCES, not duplicates. Stage 2 and 3 state, counters, retired frames, per-operation seconds, Smart-Skip and VRAM are
read from `roop.stage_telemetry` (the registry the HUD already uses); segment facts from `roop.segment_output`'s spec on
`roop.globals._segment_spec`; swap provider/precision from `roop.runtime_banner`. Only the two phases the registry has
no counter for - Stage 1 (probe/demux) and Stage 4 (custody/concat/remux) - are tracked here, as named steps.

THE FOUR TERMINAL STAGES are NOT the registry's four. The registry's Stage 1 (sparse keyframe pre-scan) and Stage 2
(active-range pre-pass) are both "Pre-scan, scene cuts & face tracking" here (S2); the registry has no "audio/demux/GOP
probe" phase (audio is muxed at the end), so S1 is a short stepped phase this module owns. Keys are `S1..S4`, never the
registry's `STAGE_n_*` names, so the two numberings cannot be confused in a log.

ETA. `AdaptiveEma` is an EMA of the throughput over FIXED ticks (completed / elapsed per tick), never of per-update
instantaneous rates: `ChunkedProgress` documents why that is wrong for a pooled producer (a bursty 50 f/s read as
39,692 f/s, 795x). Two time constants (30 s and 6 s); the fast one is followed only as far as it has shifted from the
slow one, so a 24-frame block landing at once barely moves the ETA and a real speed change (a busier scene) does.

SHARES ARE THREAD TIME. `latency_ms` is seconds summed across workers per DELIVERED frame (writer-accepted), and the
bottleneck percentage is that column's share of all recorded operation time. That is the number AGENTS.md calls "not a
speedup budget": it names where thread time goes, not what removing it would buy. The snapshot says so (`basis`).

BATCH PANEL / SYSTEM LINE (2026-11-27). While the job queue (`routes_queue`) or a multi-video `core.batch_process`
runs, the block lists every job with its state, frames, fps, time and ETA, plus a batch ETA (see `build_batch_view`).
`[B]` toggles the full list; `ROOP_DASHBOARD_BATCH_ROWS` (default 8) sets the compact one. Four meters show the
card's NVML load and the host's psutil load. `compose_live_lines` fits the block to the terminal's width and height.

MODES (`ROOP_DASHBOARD`): `auto` (default) = live on a real terminal, log otherwise; `live`; `log`; `off` (the legacy
`ChunkedProgress` lines come back). `auto` falls to `log` under CI, `TERM=dumb`, a pytest run and a Windows console that
refuses VT processing. `NO_COLOR` keeps the live layout and drops the colour.
"""
from __future__ import annotations

import atexit
import datetime
import json
import logging
import math
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
from collections import Counter, deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from roop.degrade import swallowed as _swallowed

SCHEMA = 1

# ── palette (xterm-256) ──────────────────────────────────────────────────────────────────────────────────────────
# Mid tones only, and plain bold instead of white: Pinokio also has a light theme.
RESET, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"
GOLD, YELLOW, RED, GRAY = "\033[1;38;5;178m", "\033[1;38;5;178m", "\033[1;38;5;203m", "\033[38;5;245m"
TRACK = "\033[38;5;240m"
GREEN, ORANGE, SKY, VIOLET = "\033[38;5;71m", "\033[38;5;173m", "\033[38;5;74m", "\033[38;5;103m"
RULE = "\033[38;5;240m"

# id, short name, long title, colour. S1 cyan, S2 rose, S3 green, S4 blue.
STAGES: Tuple[Tuple[str, str, str, str], ...] = (
    ("S1", "Probe", "Audio, demux & GOP/segment probe", "\033[38;5;38m"),
    ("S2", "Analysis", "Pre-scan, scene cuts & face tracking", "\033[38;5;175m"),
    ("S3", "Swap", "Core swap & restoration", "\033[38;5;72m"),
    ("S4", "Finalize", "Custody, lossless concat & remux", "\033[38;5;68m"),
)
STAGE_NAME = {s[0]: s[1] for s in STAGES}
STAGE_TITLE = {s[0]: s[2] for s in STAGES}
STAGE_COLOR = {s[0]: s[3] for s in STAGES}

PENDING, RUNNING, DONE, SKIPPED, FAILED = "PENDING", "RUNNING", "DONE", "SKIPPED", "FAILED"
RESTORED = "RESTORED"          # stage_telemetry's: the answer was loaded from a project checkpoint, the stage did not run

S1_STEPS = ("media probe", "audio stream", "segment/GOP probe", "source identity")
S4_STEPS = ("segment custody & concat", "audio remux", "output verification")

# Raw `_prof` operation names -> the seven columns of the brief's latency line. Anything recorded and not listed (and
# not ignored) is "other": it is in the denominator of the bottleneck share, so a 64% claim is 64% of ALL recorded time.
LATENCY_COLUMNS: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
    ("decode", "Decode", "Dec", ("decode",)),
    ("detect", "Detect", "Det", ("detect", "detection")),
    ("swap", "Swap", "Swp", ("swap",)),
    ("mask", "Mask/Parse", "Msk", ("mask", "mask_refine", "mask_stabilize", "occlusion_analysis")),
    ("lipsync", "Lip-Sync", "Lip", ("lipsync",)),
    ("restore", "Restore", "Rst", ("enhance", "enhance_bypass", "enhance_recombine", "detail_transfer",
                                   "identity_detail")),
    ("blend", "Color/Blend", "Bld", ("blend", "lighting")),
    ("encode", "Encode", "Enc", ("encode",)),
)
_COLUMN_OF = {raw: col[0] for col in LATENCY_COLUMNS for raw in col[3]}
# wrappers / pre-pass, not Stage 3 work. `wait_` rows are idle time (a worker or the writer blocked on a queue) and
# `mask_parse` is BiSeNet on RealityUX's helper thread, already inside its caller's `mask`: counted, they would
# inflate "other" or count the parse twice.
_IGNORED_OPS = ("frame_total", "verify", "encode_finalize", "track_", "wait_", "mask_parse")
LATENCY_BASIS = "thread-seconds per delivered frame; share = column / all recorded operation time (not a speedup budget)"

# `ChunkedProgress` bars the dashboard draws itself while a job is live; any other bar keeps its own rendering.
CLAIMED_BAR_PREFIXES = ("Processing", "Scanning keyframes", "Tracking identities", "Analyzing faces")

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


# ── what may appear on the screen while the live panel is up ─────────────────────────────────────────────────────
# Everything else a render prints goes to DETAILS_LOG only ([D] shows it live).
DETAILS_LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "render_details.log")
DETAILS_LOG_MAX = 5_000_000    # bytes; then it becomes render_details.log.1
REPEAT_MAX = 3                 # the same message (numbers aside) is shown this often per job

_ERROR = re.compile(r"\[BUG-DETECTED\]|\[CUSTODY\s+FAILED|error|exception|traceback|fatal|crash|fail(?:ed|ure)|out of memory|corrupt", re.I)
_SHOW = re.compile(_ERROR.pattern + r"""|\[(?:WARN|PERF-WARN|CUSTODY\s+OK|VRAM-GOVERNOR)\]|\[Provider\]\s+Downgrade
    |\[Resume\].*(?:part\ \d+\ is\ EMPTY|stopped|the\ merged\ video\ has)
    |warn(?:ing)?\b|needs\ review|abort|cannot|could\ not|missing|truncat|partial\ output|stopped\b|timed?\s*out
    |never\ (?:drained|returned|invoked)|non-finite|nan/inf|collapsed|unenhanced|no\ face\ was\ enhanced|nothing\ was\ restored
    |no\ target\ face\ found|no\ (?:usable\ )?driving\ audio|not\ swapped|not\ used|8-bit\ SDR-tagged|ignored
    |swap\ refused|falling\ back|code\ defect|unavailable|overriding\ max\ threads|step-down|sub-7gb.*safety|pass(?:es|ing)?\ through|hardware\ fallback
    |fallback\ triggered|zero-copy\ broken|preserving\ original|original/interpolated|untouched""".replace("\n    ", ""), re.I)
# Fallbacks that change nothing in the picture, and probes that are expected to say no.
_HIDE = re.compile("|".join((
    r"\b(?:Future|Deprecation|User|Runtime)Warning\b", r"\berrors 0$", r"^\W+TensorRT Engine Warmup", r"^\[UltraMax\] CUDA graph off",
    r"^\[Fallback\] (?:roop/)?(?:terminal_dashboard|baseline_probe|runtime_state|stage_telemetry)\.py:",
    r"^\[Fallback\] [^:]+:[^:]*: ?(?:ModuleNotFound|Import|FileNotFound)Error:", r"^\[Backend\] accept aborted by the peer",
    r"^\[A/V\] the source audio cannot be stream-copied", r"common with long H\.265", r"cudnn_conv_algo_search=DEFAULT",
    r"chunkSizeWarningLimit", r"== SWAP AUDIT", r"different artefact from the one above", r"^\[BatchSwap\] cross-frame batching OFF", r"cannot attach HDR10 mastering-display", r"failed before the first frame; continuing with",
    r"Could not delete temp file after", r"that session runs plain", r"plain session from now on", r"using the shipped path",
    r"finalize_web_video: .*; retrying with", r"using ffmpeg SOFTWARE decode", r"zero-copy path disabled .*host path used",
    r"CPU post-process used", r"full restorer output used", r"DFM discovery failed", r"^\[Distributed\] free V?RAM unknown",
    r"^HDR (?:policy probe|encoder (?:stderr|abort))", r"capability query failed", r"device name query failed", r"NVDEC process cleanup failed")), re.I)


# ── small formatting helpers ─────────────────────────────────────────────────────────────────────────────────────

def strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


def _cells(ch: str) -> int:
    """Terminal columns of one character: a Chinese, Japanese or emoji file name takes two each."""
    if ch < "\u0300":
        return 1
    return 0 if unicodedata.category(ch) in ("Mn", "Me", "Cf") else 2 if unicodedata.east_asian_width(ch) in "WF" else 1


def visible_len(text: str) -> int:
    return sum(map(_cells, strip_ansi(text)))


def pad_visible(text: str, width: int, align: str = "<") -> str:
    """`text` padded (or cut) to exactly `width` visible columns; escapes do not count."""
    n = visible_len(text)
    if n > width:
        text = truncate_visible(text, width)
        n = visible_len(text)                         # one short when a double-width character did not fit
    gap = " " * (width - n)
    return gap + text if align == ">" else text + gap


def truncate_visible(text: str, width: int) -> str:
    """`text` cut to `width` visible columns, escape sequences kept whole and the colour closed."""
    if width <= 0:
        return ""
    out, seen, i, coloured = [], 0, 0, False
    while i < len(text):
        m = _ANSI.match(text, i)
        if m:
            out.append(m.group(0))
            i, coloured = m.end(), True
            continue
        if seen + _cells(text[i]) > width:
            if coloured:                              # close the colour that may still be open
                out.append(RESET)
            break
        out.append(text[i])
        seen += _cells(text[i])
        i += 1
    return "".join(out)


def fmt_dur(seconds: Optional[float]) -> str:
    """`01m 14s`, or `1h 02m 14s` from an hour up; `--` when unknown."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "--"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}h {m:02d}m {sec:02d}s" if h else f"{m:02d}m {sec:02d}s"


def fmt_short(seconds: Optional[float]) -> str:
    """`42s`, `4m 10s`, `1h 02m`: for reading, not for lining up."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "--"
    m, s = divmod(int(round(seconds)), 60)
    return f"{s}s" if not m else f"{m}m {s:02d}s" if m < 60 else f"{m // 60}h {m % 60:02d}m"


def fmt_clock(epoch: Optional[float], ref: Optional[float] = None) -> str:
    """Local wall-clock `HH:MM:SS` of `epoch`, with `(+Nd)` when it is not on the same calendar day as `ref`."""
    if epoch is None or not math.isfinite(epoch):
        return "--:--:--"
    text = time.strftime("%H:%M:%S", time.localtime(epoch))
    if ref is not None:
        days = (datetime.date.fromtimestamp(epoch) - datetime.date.fromtimestamp(ref)).days
        if days >= 1:
            text += f" (+{days}d)"
    return text


def fmt_eta(seconds: Optional[float], eta_at: Optional[float], now: Optional[float] = None) -> str:
    """`01m 14s -> 03:24:10`, or `--` while no rate has been measured."""
    if seconds is None:
        return "--"
    return f"{fmt_dur(seconds)} -> {fmt_clock(eta_at, now)}"


def _num(v: Any, spec: str = "{:.1f}", missing: str = "--") -> str:
    try:
        if v is None or not math.isfinite(float(v)):
            return missing
        return spec.format(float(v))
    except (TypeError, ValueError):
        return missing


def _count(v: Any) -> str:
    try:
        return f"{int(v):,}"
    except (TypeError, ValueError):
        return "--"


def _r(v: Any, nd: int = 1) -> Optional[float]:
    try:
        f = float(v)
        return round(f, nd) if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _bar(pct: Optional[float], width: int, color: str, on: bool) -> str:
    p = 0.0 if pct is None else max(0.0, min(100.0, pct))
    filled = int(round(width * p / 100.0))
    if not on:
        return "[" + "#" * filled + "." * (width - filled) + "]"
    return f"{color}{'━' * filled}{TRACK}{'─' * (width - filled)}{RESET}"


# ── adaptive EMA throughput / ETA ────────────────────────────────────────────────────────────────────────────────

class AdaptiveEma:
    """EMA throughput of a monotonically growing counter, sampled on a fixed tick.

    `update(t, n)` takes the counter's cumulative value; the rate of a tick is (n - n_prev) / (t - t_prev), a ratio of
    TOTALS over a fixed interval, so how the arrivals are shaped inside the tick does not matter. Ticks closer than
    `MIN_DT` are merged (the caller may sample faster than the rate is meaningful)."""

    TAU_SLOW, TAU_FAST, MIN_DT = 30.0, 6.0, 0.5
    SHIFT_LO, SHIFT_HI = 0.25, 0.50           # relative gap between fast and slow EMA where the fast one starts / fully leads

    def __init__(self) -> None:
        self.slow: Optional[float] = None
        self.fast: Optional[float] = None
        self._last: Optional[Tuple[float, float]] = None
        self._t_start: Optional[float] = None     # where the first measured interval began

    def update(self, t: float, n: float) -> None:
        if self._last is None:
            self._last = (t, n)
            return
        lt, ln = self._last
        dt = t - lt
        if dt < self.MIN_DT:
            return
        self._last = (t, n)
        inst = max(0.0, (n - ln) / dt)
        if self.slow is None:
            if inst > 0.0:                    # the first tick(s) before any frame lands say nothing about speed
                self.slow = self.fast = inst
                self._t_start = lt
            return
        # WARM-UP. A plain EMA seeded from its first tick stays near that tick for a whole time constant, and one tick of a
        # bursty producer is mostly phase (25 frames landing at once read 50/s or 100/s depending on where the 0.5 s tick
        # fell). Until the data spans a time constant, weight each tick by dt / (time measured so far): that is the
        # cumulative mean, exact for a steady producer, and it hands over to the EMA smoothly (the EMA weight is the larger
        # of the two, so it can only speed adaptation up, never slow it).
        measured = max(t - (self._t_start if self._t_start is not None else lt), dt)
        a_slow = max(1.0 - math.exp(-dt / self.TAU_SLOW), dt / measured)
        a_fast = max(1.0 - math.exp(-dt / self.TAU_FAST), dt / measured)
        self.slow += a_slow * (inst - self.slow)
        self.fast += a_fast * (inst - self.fast)

    def pause(self) -> None:
        """The clock stands still: the time until the next `update` is not measured, the learned rate stays."""
        self._last = None

    @property
    def rate(self) -> Optional[float]:
        if self.slow is None or self.fast is None:
            return None
        gap = abs(self.fast - self.slow) / max(self.slow, 1e-9)
        w = min(1.0, max(0.0, (gap - self.SHIFT_LO) / (self.SHIFT_HI - self.SHIFT_LO)))
        return self.slow + w * (self.fast - self.slow)

    def eta(self, remaining: float) -> Optional[float]:
        r = self.rate
        if r is None or round(r, 1) <= 0.0 or remaining <= 0:      # "0.0 fps" with an ETA of years is no estimate
            return None
        return remaining / r


# ── mode / environment ───────────────────────────────────────────────────────────────────────────────────────────

def stream_is_tty() -> bool:
    try:
        return bool(sys.stdout.isatty())
    except Exception as exc:
        _swallowed("roop/terminal_dashboard.py:isatty", exc, "treated as a non-terminal")
        return False


def mode() -> str:
    """`live` | `log` | `off`. `auto` is live only on a real, ANSI-capable, non-CI, non-pytest terminal."""
    v = os.environ.get("ROOP_DASHBOARD", "auto").strip().lower()
    if v in ("0", "off", "false", "no", "none"):
        return "off"
    if v in ("log", "plain", "ci"):
        return "log"
    if v == "live":
        return "live"
    if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS") or os.environ.get("PYTEST_CURRENT_TEST"):
        return "log"
    if os.environ.get("TERM", "").lower() == "dumb":
        return "log"
    return "live" if stream_is_tty() else "log"


def _color_on() -> bool:
    return "NO_COLOR" not in os.environ


def _enable_windows_vt() -> bool:
    """Turn on ANSI processing for a classic Windows console; True when escapes will be honoured."""
    if sys.platform != "win32":
        return True
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.GetStdHandle(-11)
        mode_ = ctypes.c_ulong()
        if not k32.GetConsoleMode(h, ctypes.byref(mode_)):
            return True                                   # not a console (a pty / xterm.js host): escapes pass through
        return bool(k32.SetConsoleMode(h, mode_.value | 0x0004))
    except Exception as exc:
        _swallowed("roop/terminal_dashboard.py:vt", exc, "live mode unavailable")
        return False


# ── the swap profile (pre-flight banner) ─────────────────────────────────────────────────────────────────────────

def _safe(fn: Callable[[], Any], default: Any = None, where: str = "profile") -> Any:
    try:
        return fn()
    except Exception as exc:                              # a banner field must never take a render down
        _swallowed(f"roop/terminal_dashboard.py:{where}", exc, "field left out of the swap profile")
        return default


def _precision_label(value: Any) -> str:
    v = str(value or "").strip().lower()
    return {"mixed": "FP16", "fp16": "FP16", "bf16": "BF16", "fp8": "FP8", "int8": "INT8", "fp32": "FP32"}.get(v, v.upper() or "FP32")


def swapper_zero_copy(swap_p: Any) -> Tuple[str, str]:
    """(`ACTIVE` | `HOST-FALLBACK`, why). ACTIVE only when the swap session is on a CUDA/TensorRT provider, the
    ORT IO-binding path (`CudaOrtIOBinding`) is not switched off, and no live binding has disabled itself."""
    if swap_p is None:
        return "HOST-FALLBACK", "no swap processor"
    if os.environ.get("ROOP_ORT_IO_BINDING", "1") == "0":
        return "HOST-FALLBACK", "ROOP_ORT_IO_BINDING=0"
    session = getattr(swap_p, "model_swap_insightface", None)
    try:
        first = str((session.get_providers() or ["none"])[0]).lower() if session is not None else "none"
    except Exception as exc:
        _swallowed("roop/terminal_dashboard.py:providers", exc, "zero-copy status judged on an unknown provider")
        first = "unknown"
    if "tensorrt" not in first and "cuda" not in first:
        return "HOST-FALLBACK", f"provider {first}"
    bindings = list((getattr(swap_p, "_io_bindings", None) or {}).values())
    if bindings and not any(getattr(b, "enabled", False) for b in bindings):
        return "HOST-FALLBACK", "IO binding disabled itself at run time"
    return "ACTIVE", "IO binding live" if bindings else "IO binding armed, first call pending"


def _identity_rows(mgr: Any) -> Dict[str, Any]:
    import numpy as np
    import roop.globals as g
    sets = list(getattr(mgr, "input_face_datas", None) or getattr(g, "INPUT_FACESETS", None) or [])
    sources = []
    for i, fs in enumerate(sets):
        faces = list(getattr(fs, "faces", None) or [])
        meta = getattr(fs, "faceset_metadata", None)
        name = (meta or {}).get("name") if isinstance(meta, dict) else None
        refs = list(getattr(fs, "reference_paths", None) or [])
        emb = None
        if faces:
            e = faces[0].get("embedding") if isinstance(faces[0], dict) else getattr(faces[0], "embedding", None)
            emb = None if e is None else _r(float(np.linalg.norm(np.asarray(e, dtype=np.float32))), 3)
        bins = getattr(fs, "pose_bins", None)
        covered = sum(1 for v in (bins or {}).values() if v) if isinstance(bins, dict) else None
        sources.append({"index": i, "name": name or (os.path.basename(refs[0]) if refs else f"source #{i + 1}"),
                        "kind": ".fsz" if meta else "image", "crops": len(faces), "embedding_norm": emb,
                        "pose_coverage": f"{covered}/9 cells" if covered is not None else "n/a (no pose matrix)"})
    blend = getattr(g, "identity_blend", None)
    blend_text = None
    if isinstance(blend, dict) and blend.get("enabled", True) and blend.get("components"):
        blend_text = " + ".join(f"{c.get('name') or c.get('source') or c.get('faceset') or '?'}:{_num(c.get('weight'), '{:.2f}')}"
                                for c in blend["components"])
        dials = {k: v for k, v in (blend.get("dials") or {}).items() if v}
        if dials:
            blend_text += "  dials " + ", ".join(f"{k}={v}" for k, v in dials.items())
    return {"sources": sources, "blend": blend_text}


def _target_rows(path: Optional[str], fps: Optional[float], frames: Optional[int]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"file": os.path.basename(path) if path else None, "fps": _r(fps, 3), "frames": frames,
                           "resolution": None, "pix_fmt": None, "color": None, "audio": None}
    if not path or not os.path.isfile(path):
        return out
    info = _safe(lambda: __import__("roop.capturer", fromlist=["_probe_video"])._probe_video(path), None, "probe")
    if info:
        out["resolution"] = f"{info.get('w')}x{info.get('h')}" if info.get("w") else None
        out["pix_fmt"] = info.get("pix_fmt") or None
        out["fps"] = out["fps"] or _r(info.get("fps"), 3)
        out["frames"] = out["frames"] or info.get("frames") or None
        out["color_badge"] = info.get("color_badge")
    probe = _safe(lambda: __import__("roop.finalize_output", fromlist=["probe_container"]).probe_container(path), None, "container")
    if probe:
        video = probe.get("video") or {}
        out["audio"] = probe.get("audio") is not None
        tags = [video.get(k) for k in ("color_space", "color_primaries", "color_transfer", "color_range")]
        out["color"] = "/".join(t for t in tags if t) or "untagged"
        out["resolution"] = out["resolution"] or (f"{video.get('width')}x{video.get('height')}" if video.get("width") else None)
    return out


def _models_rows(mgr: Any) -> Dict[str, Any]:
    import roop.globals as g
    from roop import runtime_banner as rb
    cfg = getattr(g, "CFG", None)
    swap_p = rb._swap_processor(mgr)
    providers = list(getattr(g, "execution_providers", None) or [])
    first = rb._short(providers[0]) if providers else "none"
    precision = _precision_label(getattr(cfg, "trt_precision", "mixed")) if "tensorrt" in first else "FP32"
    zc, zc_why = swapper_zero_copy(swap_p)
    detector = {"model": getattr(cfg, "detector_engine", None) or getattr(g, "detector_engine", None),
                "size": getattr(g, "face_detector_size", None), "provider": first, "precision": precision,
                "threshold": _r(getattr(g, "face_detector_threshold", None), 2),
                "max_faces": "unbounded (no cap configured)"}
    swapper = {"model": getattr(swap_p, "loaded_model_key", None) or getattr(getattr(mgr, "options", None), "swap_model", None),
               "provider": rb.swap_active_provider(swap_p), "precision": rb.swap_precision(swap_p).upper(),
               "batch_mode": rb.swap_batch_mode(mgr, swap_p), "zero_copy": zc, "zero_copy_note": zc_why}
    enh = getattr(cfg, "selected_enhancer", None) or getattr(g, "selected_enhancer", None)
    chain: List[str] = []
    if enh and str(enh).lower() != "none":
        strength = getattr(cfg, "stabilize_enhancer_strength", None)
        chain.append(f"{enh}" + (f" w={_num(strength, '{:.2f}')}" if strength is not None else ""))
        if getattr(cfg, "restore_ultra_frequency_blend", False):
            chain.append("frequency separation")
    grain = getattr(cfg, "merger_grain_match", 0) or 0
    if grain:
        chain.append(f"grain closer {_num(grain, '{:.2f}')}")
    ct = getattr(cfg, "color_transfer_mode", None)
    if ct and str(ct).lower() not in ("none", "off"):
        chain.append(f"{str(ct).upper()} colour transfer" if str(ct).lower() != "lct" else "LAB colour transfer")
    regions = getattr(cfg, "parser_regions", None)
    pads = [getattr(cfg, k, None) for k in ("mask_top", "mask_bottom", "mask_left", "mask_right")]
    mask = {"engine": getattr(cfg, "mask_engine", None), "engine_2": getattr(cfg, "mask_engine_2", None),
            "box_padding": None if all(p is None for p in pads) else "/".join(_num(p, "{:g}", "?") for p in pads),
            "feather_px": _r(getattr(cfg, "face_mask_blend", None), 1),
            "erode_dilate_px": getattr(cfg, "mask_erode_dilate_radius", None),
            "bisenet_regions": list(regions) if regions else None}
    return {"detector": detector, "swapper": swapper, "restore_chain": chain, "mask": mask}


def _hardware_rows() -> Dict[str, Any]:
    import roop.globals as g
    out: Dict[str, Any] = {"gpu": None, "vram_total_gb": None, "vram_used_gb": None, "trt_cache": None,
                           "trt_cache_status": None, "openvino": "not loaded", "workers": getattr(g, "execution_threads", None),
                           "p_cores": None}
    torch = sys.modules.get("torch")
    if torch is not None:
        def _gpu():
            if torch.cuda.is_available():
                idx = int(getattr(g, "cuda_device_id", 0) or 0)
                free, total = torch.cuda.mem_get_info(idx)
                return torch.cuda.get_device_name(idx), round(total / 1024 ** 3, 2), round((total - free) / 1024 ** 3, 2)
            return None
        got = _safe(_gpu, None, "gpu")
        if got:
            out["gpu"], out["vram_total_gb"], out["vram_used_gb"] = got
    cache = os.environ.get("ROOP_TRT_CACHE_DIR", "models/trt_cache")
    if os.path.isdir(cache):
        n = sum(1 for f in os.listdir(cache) if f.endswith((".engine", ".plan")))
        out["trt_cache"], out["trt_cache_status"] = cache, f"{n} engine(s) cached" if n else "empty (first run builds)"
    else:
        out["trt_cache"], out["trt_cache_status"] = cache, "absent"
    ov = sys.modules.get("roop.openvino_runner")
    if ov is not None:
        rep = _safe(ov.report, None, "openvino") or {}
        out["openvino"] = f"{len(rep.get('sessions') or [])} session(s)" if rep.get("sessions") else "loaded, no session"
    topo = _safe(lambda: __import__("core.cpu_topology", fromlist=["get_topology"]).get_topology(), None, "topology")
    if topo is not None:
        out["p_cores"] = f"{topo.p_cores_count} P / {topo.e_cores_count} E cores"
    return out


def _job_rows(job: Dict[str, Any], mode_name: str) -> Dict[str, Any]:
    seg = job.get("segment")
    return {"id": job.get("job_id"), "mode": mode_name, "label": job.get("label"),
            "batch": f"{job['batch_index']}/{job['batch_count']}" if job.get("batch_count") and job["batch_count"] > 1 else None,
            "segment": seg}


def collect_swap_profile(mgr: Any = None, job: Optional[Dict[str, Any]] = None, source_video: Optional[str] = None,
                         fps: Optional[float] = None, frames: Optional[int] = None) -> Dict[str, Any]:
    """The pre-flight profile of one job, read from the LIVE objects (never from the config alone). Every section is
    independent: one that cannot be read is None and the banner says `n/a`, it does not hide the rest."""
    job = dict(job or {})
    seg = job.get("segment")
    if job.get("mode"):
        mode_name = job["mode"]
    elif seg:
        mode_name = "segmented"
    elif source_video and not str(source_video).lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
        mode_name = "video"
    else:
        mode_name = "image"
    if job.get("batch_count") and job["batch_count"] > 1 and not seg:
        mode_name = "batch"
    return {"job": _job_rows(job, mode_name),
            "identity": _safe(lambda: _identity_rows(mgr), None, "identity"),
            "target": _safe(lambda: _target_rows(source_video, fps, frames), None, "target"),
            "models": _safe(lambda: _models_rows(mgr), None, "models"),
            "hardware": _safe(_hardware_rows, None, "hardware")}


def _na(v: Any) -> str:
    return "n/a" if v in (None, "", [], {}) else str(v)


def profile_rows(p: Dict[str, Any]) -> List[Tuple[str, List[Tuple[str, str]]]]:
    """The banner as (section, [(label, value)]) - one source for the boxed and the plain rendering."""
    j = p.get("job") or {}
    mode_bits = [str(j.get("mode") or "?").upper()]
    seg = j.get("segment")
    if j.get("batch"):
        mode_bits.append(f"batch {j['batch']}")
    if seg:
        span = f"{seg.get('seconds'):.0f}s slices" if seg.get("seconds") else f"frames {seg.get('start')}-{seg.get('end')}"
        mode_bits.append(f"segment {seg.get('index')}/{seg.get('count')} ({span})")
    rows: List[Tuple[str, List[Tuple[str, str]]]] = [
        ("Job", [("Job ID", _na(j.get("id"))), ("Mode", " | ".join(mode_bits)) ] +
         ([("Custody dir", _na(seg.get("custody_dir")))] if seg else []))]
    ident = p.get("identity")
    if ident is None:
        rows.append(("Identity", [("Sources", "n/a")]))
    else:
        items = [(f"Source {s['index'] + 1}", f"{s['name']} ({s['kind']}) | {s['crops']} crop(s) | |e|={_num(s['embedding_norm'], '{:.2f}')} | pose {s['pose_coverage']}")
                 for s in ident["sources"]] or [("Sources", "none loaded")]
        items.append(("Blend weights", _na(ident.get("blend") or "single source (no blend)")))
        rows.append(("Identity", items))
    t = p.get("target")
    if t is None:
        rows.append(("Target media", [("Media", "n/a")]))
    else:
        badge = t.get("color_badge")
        if not badge:
            badge = _safe(lambda: __import__("roop.source_color", fromlist=["format_color_badge"]).format_color_badge(t), None, "badge")
        t_items = [
            ("File", _na(t.get("file"))),
            ("Video", f"{_na(t.get('resolution'))} @ {_num(t.get('fps'), '{:.3f}')} fps | {_count(t.get('frames'))} frames"),
            ("Format", f"{_na(t.get('pix_fmt'))} | {_na(t.get('color'))}"),
        ]
        if badge:
            t_items.append(("Color pipeline", str(badge)))
        t_items.append(("Audio", "present" if t.get("audio") else ("none" if t.get("audio") is False else "n/a")))
        rows.append(("Target media", t_items))
    m = p.get("models")
    if m is None:
        rows.append(("Model & precision chain", [("Models", "n/a")]))
    else:
        d, s, k = m["detector"], m["swapper"], m["mask"]
        regions = k.get("bisenet_regions")
        rows.append(("Model & precision chain", [
            ("Detector", f"{_na(d['model'])} {_na(d['size'])}px | {d['provider']} {d['precision']} | conf>={_num(d['threshold'], '{:.2f}')} | max faces: {d['max_faces']}"),
            ("Swapper", f"{_na(s['model'])} | {s['provider']} {s['precision']} | batch {s['batch_mode']} | zero-copy CUDA {s['zero_copy']} ({s['zero_copy_note']})"),
            ("Restore chain", " -> ".join(m["restore_chain"]) or "none"),
            ("Masking", f"{_na(k['engine'])}" + (f"+{k['engine_2']}" if k.get("engine_2") not in (None, "None", "") else "")
             + f" | box pad T/B/L/R {_na(k['box_padding'])} | feather {_num(k['feather_px'], '{:.0f}', 'n/a')}"
             + f"{'' if k['feather_px'] is None else 'px'} | erode/dilate {_na(k['erode_dilate_px'])}{'' if k['erode_dilate_px'] is None else 'px'}"
             + (f" | BiSeNet {','.join(regions)}" if regions else ""))]))
    h = p.get("hardware")
    if h is None:
        rows.append(("Hardware & threads", [("Hardware", "n/a")]))
    else:
        rows.append(("Hardware & threads", [
            ("GPU", f"{_na(h['gpu'])} | VRAM {_num(h['vram_used_gb'], '{:.2f}')}/{_num(h['vram_total_gb'], '{:.2f}')} GB used at start"),
            ("TensorRT cache", f"{_na(h['trt_cache'])} ({_na(h['trt_cache_status'])})"),
            ("OpenVINO aux", _na(h["openvino"])),
            ("CPU threads", f"{_na(h['workers'])} workers | topology {_na(h['p_cores'])} (workers pin to P-cores)")]))
    return rows


def render_profile(p: Dict[str, Any], *, color: bool, width: int = 110) -> List[str]:
    """Live: a short box with what the job is made of. Log and details file: every value, `[SwapProfile] section.label: value`."""
    if not color:
        return [f"[SwapProfile] {sec.lower().replace(' ', '_').replace('&', 'and')}.{lab.lower().replace(' ', '_')}: {val}"
                for sec, items in profile_rows(p) for lab, val in items]
    ident, t, m, h = (p.get(k) or {} for k in ("identity", "target", "models", "hardware"))
    items = [("Face from", ", ".join(str(s["name"]) for s in ident.get("sources") or [])),
             ("Video", " · ".join([str(t["resolution"])] * bool(t.get("resolution"))
                                  + [f"{_num(t.get('fps'), '{:.2f}')} fps"] * bool(t.get("fps"))
                                  + [f"{_count(t.get('frames'))} frames"] * bool(t.get("frames")))),
             ("Models", " → ".join([_na((m.get("swapper") or {}).get("model"))] + [str(x) for x in m.get("restore_chain") or []]) if m else ""),
             ("Computer", " · ".join(str(x).replace("NVIDIA GeForce ", "") for x in (h.get("gpu"), h.get("workers") and f"{h['workers']} workers") if x))]
    box = _Box(width)
    return [box.top(f"{BOLD}SWAP PROFILE{RESET}")] + [box.row(f"{GRAY}{lab:<10}{RESET} {val}") for lab, val in items if val] + [box.bottom()]


# ── system load (GPU via NVML, CPU/RAM via psutil) ───────────────────────────────────────────────────────────────

class SystemSampler:
    """GPU utilisation / temperature / power / VRAM / NVENC / NVDEC and CPU / RAM, sampled at most once a second.

    NVML reads the DEVICE, not this process: the VRAM figure includes every other program on the card (the registry's
    `vram_allocated_gb` beside it is this process's torch allocator). Every field is optional - a card without NVML,
    a driver that refuses power readings, or no psutil just leaves that field None, never an exception."""

    EVERY_S = 1.0

    def __init__(self) -> None:
        self._nvml: Any = None                 # None = not tried yet, False = unavailable, else the module
        self._handle: Any = None
        self._last = -1e9
        self._cache: Dict[str, Any] = {}
        self._proc: Any = None

    def _init_nvml(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            g = sys.modules.get("roop.globals")
            idx = int(getattr(g, "cuda_device_id", 0) or 0) if g is not None else 0
            from roop.gpu_identity import nvml_handle  # NVML ignores CUDA_VISIBLE_DEVICES
            self._handle = nvml_handle(pynvml, idx)
            self._nvml = pynvml
        except Exception as exc:
            _swallowed("roop/terminal_dashboard.py:nvml_init", exc, "GPU load left out of the system line")
            self._nvml = False

    def _gpu(self) -> Dict[str, Any]:
        if self._nvml is None:
            self._init_nvml()
        if not self._nvml:
            return {}
        n, h, out = self._nvml, self._handle, {}

        def read(key: str, fn: Callable[[], Any]) -> None:
            try:
                out[key] = fn()
            except Exception as exc:                    # one unsupported query (power on some laptops): that field only
                _swallowed(f"roop/terminal_dashboard.py:nvml_{key.strip('_')}", exc, "field left out of the system line")
                out[key] = None

        def name() -> str:
            v = n.nvmlDeviceGetName(h)
            return v.decode() if isinstance(v, bytes) else str(v)

        read("gpu_name", name)
        read("gpu_util_pct", lambda: int(n.nvmlDeviceGetUtilizationRates(h).gpu))
        read("gpu_temp_c", lambda: int(n.nvmlDeviceGetTemperature(h, 0)))
        read("gpu_power_w", lambda: round(n.nvmlDeviceGetPowerUsage(h) / 1000.0, 0))
        read("gpu_power_limit_w", lambda: round(n.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0, 0))
        read("nvenc_pct", lambda: int(n.nvmlDeviceGetEncoderUtilization(h)[0]))
        read("nvdec_pct", lambda: int(n.nvmlDeviceGetDecoderUtilization(h)[0]))

        def mem():
            m = n.nvmlDeviceGetMemoryInfo(h)
            return round(m.used / 1024 ** 3, 2), round(m.total / 1024 ** 3, 2)

        read("_mem", mem)
        used_total = out.pop("_mem", None)
        out["gpu_mem_used_gb"], out["gpu_mem_total_gb"] = used_total if used_total else (None, None)
        return out

    def _host(self) -> Dict[str, Any]:
        try:
            import psutil
        except Exception as exc:
            _swallowed("roop/terminal_dashboard.py:psutil_import", exc, "host load left out of the system line")
            return {}
        out: Dict[str, Any] = {}
        try:
            out["cpu_pct"] = round(float(psutil.cpu_percent(interval=None)), 0)
            vm = psutil.virtual_memory()
            out["ram_used_gb"] = round((vm.total - vm.available) / 1024 ** 3, 1)
            out["ram_total_gb"] = round(vm.total / 1024 ** 3, 1)
            if self._proc is None:
                self._proc = psutil.Process()
            out["proc_rss_gb"] = round(self._proc.memory_info().rss / 1024 ** 3, 2)
            out["proc_threads"] = int(self._proc.num_threads())
        except Exception as exc:
            _swallowed("roop/terminal_dashboard.py:psutil", exc, "host load left out of the system line")
        return out

    def sample(self, now: float) -> Dict[str, Any]:
        if self._cache and now - self._last < self.EVERY_S:
            return self._cache
        self._last = now
        self._cache = {**self._gpu(), **self._host()}
        return self._cache


def _load_color(pct: Optional[float], warn: float = 60.0, hot: float = 85.0) -> str:
    if pct is None:
        return GRAY
    return RED if pct >= hot else (YELLOW if pct >= warn else GREEN)


def _meter(pct: Optional[float], width: int, color: bool) -> str:
    return _bar(pct, width, _load_color(pct), color) if color else _bar(pct, width, "", False)


def render_system_line(sysv: Optional[Dict[str, Any]], *, color: bool, width: int = 110, _compact: bool = False) -> str:
    """`GPU RTX 4070 ███░ 87% · 71°C · 142/200 W · VRAM 9.10/12.00 GB · NVENC 34% · NVDEC 0% │ CPU 34% · RAM ...`."""
    if not sysv:
        return ""
    c = (lambda code, text: f"{code}{text}{RESET}") if color else (lambda code, text: text)
    lab = (lambda text: f"{GRAY}{text}{RESET}") if color else (lambda text: text)
    meter_w = 0 if _compact else (10 if width >= 150 else 6)
    parts: List[str] = []
    util = sysv.get("gpu_util_pct")
    if util is not None or sysv.get("gpu_name"):
        name = str(sysv.get("gpu_name") or "GPU").replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
        meter = f"{_meter(util, meter_w, color)} " if meter_w else ""
        gpu = f"{c(BOLD, 'GPU') if color else 'GPU'} {'' if _compact else name + ' '}{meter}{c(_load_color(util), _num(util, '{:.0f}') + '%')}"
        temp = sysv.get("gpu_temp_c")
        if temp is not None:
            gpu += f" · {c(_load_color(temp, 70, 82), f'{temp}°C')}"
        pw, pl = sysv.get("gpu_power_w"), sysv.get("gpu_power_limit_w")
        if pw is not None:
            gpu += f" · {_num(pw, '{:.0f}')}" + (f"/{_num(pl, '{:.0f}')}" if pl and not _compact else "") + " W"
        parts.append(gpu)
    mu, mt = sysv.get("gpu_mem_used_gb"), sysv.get("gpu_mem_total_gb")
    if mu is not None and mt:
        mp = 100.0 * mu / mt
        parts.append(f"{lab('VRAM')} {c(_load_color(mp, 75, 92), _num(mu, '{:.2f}'))}/{_num(mt, '{:.2f}')} GB")
    for key, label in ((("nvenc_pct", "NVENC"),) if _compact else (("nvenc_pct", "NVENC"), ("nvdec_pct", "NVDEC"))):
        if sysv.get(key) is not None:
            parts.append(f"{lab(label)} {_num(sysv[key], '{:.0f}')}%")
    host: List[str] = []
    if sysv.get("cpu_pct") is not None:
        meter = f"{_meter(sysv['cpu_pct'], meter_w, color)} " if meter_w else ""
        host.append(f"{c(BOLD, 'CPU') if color else 'CPU'} {meter}{c(_load_color(sysv['cpu_pct']), _num(sysv['cpu_pct'], '{:.0f}') + '%')}")
    if sysv.get("ram_total_gb"):
        rp = 100.0 * (sysv.get("ram_used_gb") or 0) / sysv["ram_total_gb"]
        host.append(f"{lab('RAM')} {c(_load_color(rp, 75, 90), _num(sysv.get('ram_used_gb')))}/{_num(sysv['ram_total_gb'])} GB")
    if sysv.get("proc_rss_gb") is not None:
        host.append(f"{lab('app')} {_num(sysv['proc_rss_gb'], '{:.2f}')} GB" +
                    (f" / {sysv['proc_threads']} thr" if sysv.get("proc_threads") and not _compact else ""))
    sep = f" {RULE}│{RESET} " if color else " | "
    left = " · ".join(parts)
    right = " · ".join(host)
    line = left + (sep if left and right else "") + right
    if visible_len(line) > width and not _compact:
        return render_system_line(sysv, color=color, width=width, _compact=True)
    return line


def render_system_log_line(sysv: Optional[Dict[str, Any]], stamp: str) -> str:
    if not sysv:
        return ""
    keys = ("gpu_util_pct", "gpu_temp_c", "gpu_power_w", "gpu_mem_used_gb", "gpu_mem_total_gb", "nvenc_pct", "nvdec_pct",
            "cpu_pct", "ram_used_gb", "ram_total_gb", "proc_rss_gb")
    bits = [f"{k}={sysv[k]}" for k in keys if sysv.get(k) is not None]
    return f"[System] t={stamp} " + " ".join(bits) if bits else ""


# ── the batch / queue view ───────────────────────────────────────────────────────────────────────────────────────
#
# SOURCES. Two things run several targets in a row, and the dashboard reads each from where it already lives:
#   * the job queue (routes_queue.py, "Run all queued videos" / Batch Matrix) registers `set_batch_source`: a callable
#     that returns its job list, or None when it is not running or its lock is busy (a render must never wait on it);
#   * `core.batch_process` with several videos stamps `batch_files` (the ordered target names) on the job.
# Per-job results (frames written, elapsed, average fps) are recorded HERE at `end_job`, keyed by job id and by file
# name, because the queue's own progress snapshot has no frame counts.
#
# BATCH ETA is (what is left of the current job) + (queued jobs) x (mean wall time of the jobs this run finished).
# With no finished job yet the current job's own projection (elapsed + its ETA) stands in, and `eta_basis` says which.
# It assumes the queued clips are like the finished ones; a 10-minute clip after three 20-second ones will be wrong,
# and the basis is printed so it reads as the estimate it is.

BATCH_DONE, BATCH_FAILED, BATCH_STOPPED, BATCH_RUNNING, BATCH_QUEUED = "done", "failed", "stopped", "running", "queued"
_BATCH_CATEGORY = {
    "COMPLETED": BATCH_DONE, "FINISHED": BATCH_DONE, "DONE": BATCH_DONE,
    "FAILED": BATCH_FAILED,
    "CANCELLED": BATCH_STOPPED, "INTERRUPTED": BATCH_STOPPED, "STOPPED": BATCH_STOPPED,
    "PREPARING": BATCH_RUNNING, "PROCESSING": BATCH_RUNNING, "PAUSE_REQUESTED": BATCH_RUNNING, "PAUSED": BATCH_RUNNING,
    "RUNNING": BATCH_RUNNING,
    "QUEUED": BATCH_QUEUED, "RECOVERABLE": BATCH_QUEUED, "PENDING": BATCH_QUEUED,
}
_BATCH_STYLE = {   # category -> (icon, plain tag, colour)
    BATCH_DONE: ("✔", "[ok]", GREEN), BATCH_FAILED: ("✖", "[FAIL]", RED), BATCH_STOPPED: ("■", "[stop]", ORANGE),
    BATCH_RUNNING: ("▶", "[run]", GOLD), BATCH_QUEUED: ("○", "[wait]", SKY),
}

_batch_source: Optional[Callable[[], Optional[Dict[str, Any]]]] = None


def set_batch_source(fn: Optional[Callable[[], Optional[Dict[str, Any]]]]) -> None:
    """Register the queue's job-list reader (None unregisters). It must not block: return None when busy."""
    global _batch_source
    _batch_source = fn


def batch_category(state: Any) -> str:
    return _BATCH_CATEGORY.get(str(state or "").upper(), BATCH_QUEUED)


def build_batch_view(src: Optional[Dict[str, Any]], history: Dict[str, Dict[str, Any]], wall: float,
                     live: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """The JSON-safe batch panel: rows, counts, batch elapsed / ETA. None for a single job (nothing to list).

    `src` = {"source", "jobs": [{id, name, state, started, finished, error, segment, frames_total, output}],
             "current", "run_started"}; `live` = the running job's numbers from this dashboard's own snapshot."""
    if not src or not src.get("jobs"):
        return None
    jobs = list(src["jobs"])
    if len(jobs) < 2:
        return None
    live = live or {}
    current_id = src.get("current")
    run_started = src.get("run_started")
    rows: List[Dict[str, Any]] = []
    counts = {k: 0 for k in (BATCH_DONE, BATCH_FAILED, BATCH_STOPPED, BATCH_RUNNING, BATCH_QUEUED)}
    finished_walls: List[float] = []
    current_pos = None
    for pos, j in enumerate(jobs, 1):
        cat = batch_category(j.get("state"))
        is_current = (current_id is not None and j.get("id") == current_id) or (current_id is None and cat == BATCH_RUNNING)
        if is_current:
            cat = BATCH_RUNNING
            current_pos = current_pos or pos
        counts[cat] += 1
        rec = history.get(str(j.get("id"))) if j.get("id") else None
        if rec is None and cat in (BATCH_DONE, BATCH_FAILED, BATCH_STOPPED) and not j.get("id"):
            rec = history.get("file:" + str(j.get("name")))
        started, finished = j.get("started") or None, j.get("finished") or None
        row: Dict[str, Any] = {"pos": pos, "id": j.get("id"), "name": j.get("name") or f"job {pos}", "state": j.get("state"),
                               "category": cat, "current": bool(is_current), "segment": j.get("segment"),
                               "frames_done": None, "frames_total": j.get("frames_total"), "fps": None,
                               "elapsed_s": None, "eta_s": None, "finished_at": None,
                               "note": j.get("error") or j.get("output") or ""}
        if is_current:
            row.update(frames_done=live.get("frames_done"), frames_total=live.get("frames_total") or row["frames_total"],
                       fps=live.get("fps"), eta_s=live.get("eta_s"), stage=live.get("stage"), pct=live.get("pct"),
                       elapsed_s=_r(wall - started, 1) if started else live.get("elapsed_s"))
            if not row["note"]:
                row["note"] = live.get("stage_title") or ""
        elif cat in (BATCH_DONE, BATCH_FAILED, BATCH_STOPPED):
            if started and finished and finished >= started:
                row["elapsed_s"] = _r(finished - started, 1)
            if rec:
                row["elapsed_s"] = row["elapsed_s"] if row["elapsed_s"] is not None else rec.get("elapsed_s")
                row.update(frames_done=rec.get("frames"), frames_total=rec.get("frames_total") or row["frames_total"],
                           fps=rec.get("fps_avg"))
                finished = finished or rec.get("finished_at")
            row["finished_at"] = _r(finished, 0) if finished else None
            this_run = run_started is None or (finished is not None and finished >= run_started - 1.0)
            if cat == BATCH_DONE and this_run and row["elapsed_s"]:
                finished_walls.append(float(row["elapsed_s"]))
        rows.append(row)
    total = len(rows)
    ended = counts[BATCH_DONE] + counts[BATCH_FAILED] + counts[BATCH_STOPPED]
    cur_frac = 0.0
    cur_row = next((r for r in rows if r["current"]), None)
    if cur_row is not None and live.get("job_frac") is not None:
        cur_frac = max(0.0, min(1.0, float(live["job_frac"])))
    # ETA
    queued = counts[BATCH_QUEUED]
    per_job = basis = None
    if finished_walls:
        per_job, basis = sum(finished_walls) / len(finished_walls), f"mean of {len(finished_walls)} finished job(s)"
    cur_left = None
    if cur_row is not None:
        if cur_row.get("eta_s") is not None and live.get("stage") == "S3":
            cur_left = float(cur_row["eta_s"])
            if per_job is None and cur_row.get("elapsed_s") is not None:
                per_job, basis = float(cur_row["elapsed_s"]) + cur_left, "current job's projection"
        elif per_job is not None and cur_row.get("elapsed_s") is not None:
            cur_left = max(0.0, per_job - float(cur_row["elapsed_s"]))
    eta_s = None
    if queued == 0 and cur_row is None:
        basis = None                                     # nothing left to estimate
    elif per_job is not None and (cur_row is None or cur_left is not None):
        eta_s = (cur_left or 0.0) + queued * per_job
    elif queued == 0 and cur_left is not None:
        eta_s, basis = cur_left, "current job"
    elapsed = (wall - run_started) if run_started else None
    if elapsed is None:
        starts = [wall - r["elapsed_s"] for r in rows if r["current"] and r["elapsed_s"] is not None]
        elapsed = (wall - min(starts)) if starts else None
    return {"source": src.get("source") or "queue", "total": total, "counts": counts, "ended": ended,
            "current_pos": current_pos, "progress_jobs": _r(ended + cur_frac, 2),
            "pct": _r(100.0 * (ended + cur_frac) / total, 1) if total else None,
            "elapsed_s": _r(elapsed, 1) if elapsed is not None else None,
            "eta_s": None if eta_s is None else int(round(eta_s)), "eta_at": None if eta_s is None else _r(wall + eta_s, 0),
            "eta_basis": basis, "per_job_s": _r(per_job, 1), "paused": bool(src.get("paused")), "rows": rows}


def _batch_window(rows: List[Dict[str, Any]], max_rows: int) -> Tuple[int, int]:
    """[start, end) of the rows to print: the running job with up to two finished ones before it, then queued ones."""
    n = len(rows)
    if n <= max_rows:
        return 0, n
    cur = next((i for i, r in enumerate(rows) if r["current"]), None)
    if cur is None:
        cur = next((i for i, r in enumerate(rows) if r["category"] == BATCH_QUEUED), n - 1)
    start = max(0, cur - 2)
    end = min(n, start + max_rows)
    start = max(0, end - max_rows)
    return start, end


def _fmt_frames(done: Any, total: Any) -> str:
    if done is None and total is None:
        return "--"
    if total:
        return f"{_count(done) if done is not None else '--'}/{_count(total)}"
    return _count(done)


def render_batch_lines(batch: Optional[Dict[str, Any]], *, color: bool, width: int = 110, max_rows: int = 8,
                       compact: bool = False, now: Optional[float] = None, title: str = "BATCH") -> List[str]:
    """The queue panel: a full-width rule with the counts, a batch progress bar, and one row per job."""
    if not batch:
        return []
    cnt = batch["counts"]
    c = (lambda code, text: f"{code}{text}{RESET}") if color else (lambda code, text: text)

    def tag(cat: str, n: int, word: str) -> str:
        icon, plain, col = _BATCH_STYLE[cat]
        return c(col, f"{icon} {n} {word}") if color else f"{n} {word}"

    pos = batch.get("current_pos")
    head = f"{title} {pos}/{batch['total']}" if pos else f"{title} {batch['total']} jobs"
    summary = " · ".join([tag(BATCH_DONE, cnt[BATCH_DONE], "done"), tag(BATCH_FAILED, cnt[BATCH_FAILED], "failed")]
                         + ([tag(BATCH_STOPPED, cnt[BATCH_STOPPED], "stopped")] if cnt[BATCH_STOPPED] else [])
                         + [tag(BATCH_RUNNING, cnt[BATCH_RUNNING], "running"), tag(BATCH_QUEUED, cnt[BATCH_QUEUED], "queued")])
    timing = f"elapsed {fmt_dur(batch.get('elapsed_s'))}"
    basis = ""
    if batch.get("paused"):
        timing += " · " + c(ORANGE, "QUEUE PAUSED")
    elif batch.get("eta_s") is not None:
        timing += f" · batch ETA {fmt_eta(batch['eta_s'], batch.get('eta_at'), now)}"
        if batch.get("eta_basis"):
            basis = c(GRAY, f" ({batch['eta_basis']})") if color else f" ({batch['eta_basis']})"
    elif cnt[BATCH_QUEUED] or cnt[BATCH_RUNNING]:
        timing += " · batch ETA --"
    title_txt = c(BOLD + VIOLET, head) if color else head
    # Narrow terminal: the ETA's basis goes first, then the timing, then the counts are cut.
    for text in (f"{title_txt}  {summary}  {timing}{basis}", f"{title_txt}  {summary}  {timing}", f"{title_txt}  {summary}"):
        if visible_len(text) + 6 <= width:
            break
    out = [rule_line(text, color=color, width=width)]
    # progress bar across the whole width
    label = f"{_num(batch.get('progress_jobs'), '{:.2f}')}/{batch['total']} jobs"
    pct_txt = f"{_num(batch.get('pct')):>5}%"
    bar_w = max(10, width - len(label) - len(pct_txt) - 10 - (0 if color else 2))
    out.append(f"{c(VIOLET, 'Batch') if color else 'Batch'} {_bar(batch.get('pct'), bar_w, VIOLET, color)} "
               f"{c(GOLD, pct_txt) if color else pct_txt}  {label}")
    if compact:
        return out
    rows = batch["rows"]
    # columns: pos, status, file (flex), frames, fps, time, eta/finished, note (rest)
    narrow = width < 100
    w_pos, w_st, w_fr, w_fps, w_t, w_eta = (4, 9, 11, 8, 8, 13) if narrow else (4, 9, 15, 9, 10, 24)
    fixed = w_pos + w_st + w_fr + w_fps + w_t + w_eta + 7
    w_note = max(0, min(48, (width - fixed) // 3))
    w_name = max(14, width - fixed - w_note)
    if w_note < 8:
        w_name, w_note = max(14, width - fixed), 0
    hdr_cells = [pad_visible("#", w_pos, ">"), pad_visible("STATUS", w_st), pad_visible("FILE", w_name),
                 pad_visible("FRAMES", w_fr, ">"), pad_visible("FPS", w_fps, ">"), pad_visible("TIME", w_t, ">"),
                 pad_visible("ETA / DONE AT" if narrow else "ETA / FINISHED", w_eta)] + ([pad_visible("NOTE", w_note)] if w_note else [])
    hdr = " ".join(hdr_cells)
    out.append(c(GRAY, hdr) if color else hdr)
    start, end = _batch_window(rows, max(1, max_rows))
    hidden_before, hidden_after = rows[:start], rows[end:]
    for r in rows[start:end]:
        cat = r["category"]
        icon, plain, col = _BATCH_STYLE[cat]
        status_word = {"done": "done", "failed": "FAILED", "stopped": "stopped", "running": "running",
                       "queued": "queued"}[cat]
        if cat == BATCH_RUNNING and str(r.get("state") or "").upper() in ("PAUSED", "PAUSE_REQUESTED"):
            status_word = "paused"
        if cat == BATCH_QUEUED and str(r.get("state") or "").upper() == "RECOVERABLE":
            status_word = "resume"
        status = f"{icon} {status_word}" if color else status_word
        name = str(r["name"])
        seg = r.get("segment")
        if isinstance(seg, dict) and seg.get("index") and seg.get("count"):
            name += f" [seg {seg['index']}/{seg['count']}]"
        if cat == BATCH_RUNNING and r.get("stage"):
            name = f"{name}  {r['stage']}" + (f" {_num(r.get('pct'))}%" if r.get("pct") is not None else "")
        fps = f"{_num(r.get('fps'))} fps" if r.get("fps") is not None else "--"
        t = fmt_dur(r.get("elapsed_s")) if r.get("elapsed_s") is not None else "--"
        if cat == BATCH_RUNNING:
            if r.get("eta_s") is None:
                eta = "ETA --"
            elif narrow:
                eta = f"ETA {fmt_dur(r['eta_s'])}"
            else:
                eta = f"ETA {fmt_eta(r['eta_s'], (now + r['eta_s']) if now is not None else None, now)}"
        elif r.get("finished_at"):
            eta = f"at {fmt_clock(r['finished_at'], now)}"
        else:
            eta = ""
        cells = [pad_visible(str(r["pos"]), w_pos, ">"), pad_visible(status, w_st), pad_visible(name, w_name),
                 pad_visible(_fmt_frames(r.get("frames_done"), r.get("frames_total")), w_fr, ">"),
                 pad_visible(fps, w_fps, ">"), pad_visible(t, w_t, ">"), pad_visible(eta, w_eta)]
        if w_note:
            cells.append(truncate_visible(str(r.get("note") or ""), w_note))
        line = " ".join(cells).rstrip()
        if color:
            if cat == BATCH_RUNNING:
                line = f"{BOLD}{col}{line}{RESET}"
            elif cat == BATCH_QUEUED:
                line = f"{SKY}{line}{RESET}"
            elif cat == BATCH_FAILED:
                line = f"{RED}{line}{RESET}"
            elif cat == BATCH_STOPPED:
                line = f"{ORANGE}{line}{RESET}"
            else:
                line = f"{GREEN}{line}{RESET}"
        out.append(line)
    if hidden_before or hidden_after:
        bits = []
        if hidden_before:
            hb = {k: sum(1 for r in hidden_before if r["category"] == k) for k in _BATCH_STYLE}
            bits.append(f"{len(hidden_before)} earlier (" + ", ".join(f"{v} {k}" for k, v in hb.items() if v) + ")")
        if hidden_after:
            bits.append(f"{len(hidden_after)} more below (" + ", ".join(
                f"{v} {k}" for k, v in {k: sum(1 for r in hidden_after if r["category"] == k) for k in _BATCH_STYLE}.items() if v) + ")")
        more = "      … " + " · ".join(bits) + ("   [B] show all" if color else "")
        out.append(c(GRAY, more) if color else more)
    return out


def render_batch_log_lines(batch: Optional[Dict[str, Any]], stamp: str, rows: bool = False) -> List[str]:
    """ANSI-free `[Batch]` records: one summary line, plus one line per job when `rows`."""
    if not batch:
        return []
    cnt = batch["counts"]
    head = (f"[Batch] t={stamp} job={batch.get('current_pos') or '-'}/{batch['total']} done={cnt[BATCH_DONE]} "
            f"failed={cnt[BATCH_FAILED]} stopped={cnt[BATCH_STOPPED]} running={cnt[BATCH_RUNNING]} queued={cnt[BATCH_QUEUED]} "
            f"pct={_num(batch.get('pct'))} elapsed={fmt_dur(batch.get('elapsed_s'))}")
    head += " paused=yes" if batch.get("paused") else f" eta={fmt_eta(batch.get('eta_s'), batch.get('eta_at'))}"
    if batch.get("eta_basis") and batch.get("eta_s") is not None:
        head += f" eta_basis={batch['eta_basis'].replace(' ', '_')}"
    out = [head]
    if rows:
        for r in batch["rows"]:
            rec = (f"[Batch] #{r['pos']} state={r.get('state')} file={r['name']} "
                   f"frames={_fmt_frames(r.get('frames_done'), r.get('frames_total'))} "
                   f"fps={_num(r.get('fps'))} time={fmt_dur(r.get('elapsed_s'))}")
            if r.get("note"):
                rec += f" note={r['note']}"
            out.append(rec)
    return out


def render_batch_summary(batch: Optional[Dict[str, Any]], *, color: bool, width: int = 110) -> List[str]:
    """The table printed once when the whole queue is over: every job, plus totals."""
    if not batch:
        return []
    lines = render_batch_lines(batch, color=color, width=width, max_rows=10 ** 6, title="BATCH FINISHED")
    rows = batch["rows"]
    frames = sum(int(r["frames_done"]) for r in rows if r.get("frames_done") and r["category"] == BATCH_DONE)
    busy = sum(float(r["elapsed_s"]) for r in rows if r.get("elapsed_s") and r["category"] != BATCH_QUEUED)
    tot = (f"Totals: {batch['counts'][BATCH_DONE]}/{batch['total']} done · {_count(frames)} frames written · "
           f"render time {fmt_dur(busy)}" + (f" · mean {frames / busy:.1f} fps" if busy > 0 and frames else "")
           + (f" · wall {fmt_dur(batch.get('elapsed_s'))}" if batch.get("elapsed_s") else ""))
    lines.append(f"{BOLD}{tot}{RESET}" if color else tot)
    lines.append(rule_line("", color=color, width=width))
    return lines


def rule_line(text: str, *, color: bool, width: int, char: str = "─", lead: int = 2) -> str:
    """`── text ─────────` filled to exactly `width` visible columns."""
    ch = char if color else "-"
    body = f" {text} " if text else ""
    fill = max(0, width - lead - visible_len(body))
    if color:
        return truncate_visible(f"{RULE}{ch * lead}{RESET}{body}{RULE}{ch * fill}{RESET}", width)
    return truncate_visible(ch * lead + body + ch * fill, width)


class _Box:
    """Rounded frame of the live panel; every line it returns is exactly `width` columns."""
    MAX_WIDTH = 170                # past this the eye loses the row between its name and its numbers

    def __init__(self, width: int) -> None:
        self.width = min(width, self.MAX_WIDTH)
        self.inner = self.width - 6

    def top(self, left: str, right: str = "") -> str:
        right = f" {right} {RULE}─" if right else ""
        left = truncate_visible(left, self.width - visible_len(right) - 6)
        fill = self.width - visible_len(left) - visible_len(right) - 6
        return f"{RULE}╭─{RESET} {left} {RULE}{'─' * fill}─{RESET}{right}{RULE}╮{RESET}"

    def row(self, text: str = "") -> str:
        return f"{RULE}│{RESET}  {pad_visible(text, self.inner)}  {RULE}│{RESET}"

    def bottom(self) -> str:
        return f"{RULE}╰{'─' * (self.width - 2)}╯{RESET}"


# 3 x 5 pixels per sign, drawn two pixel rows to a text line.
_DIGITS = {"0": "xxxx.xx.xx.xxxx", "1": ".x.xx..x..x.xxx", "2": "xxx..xxxxx..xxx", "3": "xxx..xxxx..xxxx", "4": "x.xx.xxxx..x..x",
           "5": "xxxx..xxx..xxxx", "6": "xxxx..xxxx.xxxx", "7": "xxx..x..x..x..x", "8": "xxxx.xxxxx.xxxx", "9": "xxxx.xxxx..xxxx",
           "%": "x.x..x.x.x..x.x"}


def big_text(text: str) -> List[str]:
    """`text` (digits and %) three lines high."""
    out = []
    for top in (0, 2, 4):
        cells = []
        for ch in text:
            px = _DIGITS[ch] + "..."
            cells.append("".join(" ▀▄█"[(px[top * 3 + x] == "x") + 2 * (px[top * 3 + 3 + x] == "x")] for x in range(3)))
        out.append(" ".join(cells))
    return out


# ── the manager ──────────────────────────────────────────────────────────────────────────────────────────────────

class _LiveTerminal:
    """A redrawn block under the scrolling output. stdout/stderr are proxied while it lives, so anything else that
    prints is written ABOVE the block (erase, write, redraw) instead of landing inside it.

    With `keep`, only whole lines are written, and only what `keep(line)` returns of them (None = not on the screen)."""

    PARTIAL_VALVE_S = 2.0

    def __init__(self, real_out, keep: Optional[Callable[[str], Optional[str]]] = None) -> None:
        self.real = real_out
        self.keep = keep
        self._open: Dict[Tuple[int, int], str] = {}      # (stream, thread) -> its line that has no end yet
        self.lock = threading.RLock()
        self.lines: List[str] = []
        self.drawn = 0
        self.at_line_start = True
        self._partial_since: Optional[float] = None
        self._saved: Optional[Tuple[Any, Any]] = None
        self._cursor_hidden = False

    # -- raw writes (lock held) --
    def _w(self, text: str, stream: Any = None) -> None:
        stream = stream or self.real
        try:
            stream.write(text)
        except UnicodeEncodeError:
            enc = getattr(stream, "encoding", None) or "ascii"
            stream.write(text.encode(enc, "replace").decode(enc, "replace"))
        except OSError as exc:                            # Windows refuses a console write now and then; the next repaint is 0.25 s away
            _swallowed("roop/terminal_dashboard.py:write", exc, "one terminal write lost")
        try:
            stream.flush()
        except Exception as exc:
            _swallowed("roop/terminal_dashboard.py:flush", exc, "terminal flush skipped")

    @staticmethod
    def _width() -> int:
        return max(20, shutil.get_terminal_size((120, 30)).columns - 1)

    @staticmethod
    def _height() -> int:
        return max(4, shutil.get_terminal_size((120, 30)).lines - 1)

    def _paint_locked(self) -> None:
        if not self.lines:
            return
        width = self._width()
        # A block taller than the viewport cannot be redrawn in place (cursor-previous-line stops at the top row, so
        # every repaint would leave a copy in the scrollback). Keep the TOP of the block - the header and stages.
        lines = self.lines[:self._height()]
        buf = [f"\x1b[{self.drawn}F"] if self.drawn else []
        for ln in lines:
            buf.append(truncate_visible(ln, width) + "\x1b[K\n")
        if len(lines) < self.drawn:
            buf.append("\x1b[J")
        self._w("".join(buf))
        self.drawn = len(lines)

    def _erase_locked(self) -> None:
        if self.drawn:
            self._w(f"\x1b[{self.drawn}F\x1b[J")
            self.drawn = 0

    # -- public --
    def set_lines(self, lines: List[str]) -> None:
        with self.lock:
            self.lines = list(lines)
            if self.at_line_start:
                self._paint_locked()
            elif self._partial_since is not None and time.monotonic() - self._partial_since > self.PARTIAL_VALVE_S:
                self._w("\n")                             # a foreign writer left a line open: close it, then show the block
                self.at_line_start, self._partial_since = True, None
                self._paint_locked()

    def foreign(self, stream, text: str) -> int:
        """What anything else prints."""
        if self.keep is None:
            return self._above(stream, text)
        with self.lock:
            key = (id(stream), threading.get_ident())
            *lines, rest = (self._open.pop(key, "") + text).split("\n")
            if rest:                                      # of a bar redrawn with \r only the last state counts
                self._open[key] = rest[max(0, rest.rfind("\r", 0, len(rest) - 1)):][-8000:]
            shown = [s for s in map(self.keep, lines) if s is not None]
            if shown:
                self._above(stream, "\n".join(shown) + "\n")
        return len(text)

    def _above(self, stream, text: str) -> int:
        with self.lock:
            self._erase_locked()
            self._w(text, stream)
            if text:
                self.at_line_start = text.endswith("\n")
                self._partial_since = None if self.at_line_start else (self._partial_since or time.monotonic())
            if self.at_line_start:
                self._paint_locked()
            return len(text)

    def print_above(self, lines: List[str]) -> None:
        self._above(self.real, "".join(ln + "\n" for ln in lines))

    def install(self) -> None:
        with self.lock:
            self._saved = (sys.stdout, sys.stderr)
            self._proxies = sys.stdout, sys.stderr = _Proxy(self._saved[0], self), _Proxy(self._saved[1], self)
            self._w("\x1b[?25l")
            self._cursor_hidden = True
        self._move_log_handlers(self._saved, self._proxies)

    @staticmethod
    def _move_log_handlers(old, new) -> None:
        """A logging handler keeps the stream it was made with (uvicorn's), so it would write into the block. Never
        call this with `self.lock` held: a handler that is writing holds its own lock and waits for ours."""
        for logger in (logging.root, *list(logging.root.manager.loggerDict.values())):
            for h in getattr(logger, "handlers", ()):
                for a, b in zip(old, new):
                    if isinstance(h, logging.StreamHandler) and h.stream is a:
                        try:
                            h.setStream(b)
                        except (OSError, ValueError) as exc:      # it flushes the old stream first
                            _swallowed("roop/terminal_dashboard.py:log_handler", exc, "a log handler keeps its stream")
                        break

    def uninstall(self, leave: List[str]) -> None:
        if self._saved is not None:
            self._move_log_handlers(self._proxies, self._saved)
        with self.lock:
            left = [s for s in map(self.keep, list(self._open.values())) if s is not None] if self.keep else []
            self._open.clear()
            self.keep = None                              # whoever still holds a proxy prints plainly from here on
            if left:
                self.print_above(left)
            self._erase_locked()
            self.lines = []
            if leave:
                self._w("".join(ln + "\n" for ln in leave))
            if self._cursor_hidden:
                self._w("\x1b[?25h")
                self._cursor_hidden = False
            if self._saved is not None:
                if isinstance(sys.stdout, _Proxy):        # someone may have wrapped us since: only undo our own layer
                    sys.stdout = self._saved[0]
                if isinstance(sys.stderr, _Proxy):
                    sys.stderr = self._saved[1]
                self._saved = None


class _Proxy:
    def __init__(self, real, term: _LiveTerminal) -> None:
        self._real, self._term = real, term

    def write(self, s):
        return self._term.foreign(self._real, s if isinstance(s, str) else str(s))

    def flush(self):
        try:
            self._real.flush()
        except Exception as exc:
            _swallowed("roop/terminal_dashboard.py:proxy_flush", exc, "proxied flush skipped")

    def __getattr__(self, name):
        return getattr(self._real, name)


def _idle_snapshot() -> Dict[str, Any]:
    return {"schema": SCHEMA, "active": False}


class TerminalProgressManager:
    """Tracks the four terminal stages of the current job and paints them. Never raises into the render."""

    TICK_S = 0.25                  # snapshot + live repaint (4 Hz)
    LOG_EVERY_S = 2.0              # plain-log cadence
    WINDOW_S = 10.0                # trailing window of the per-frame latency split

    def __init__(self, clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time) -> None:
        self._clock, self._wall = clock, wall
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._term: Optional[_LiveTerminal] = None
        self._snap: Dict[str, Any] = _idle_snapshot()
        self._active = False
        self._mode = "off"
        self._input_thread: Optional[threading.Thread] = None
        self._detail_telemetry: bool = False
        self._throttle_mode: bool = False
        self._flash_message: Optional[str] = None
        self._flash_message_expiry: float = 0.0
        # Outlive a job: per-job results for the batch panel, the [B] toggle, the system sampler.
        self._history: Dict[str, Dict[str, Any]] = {}
        self._batch_expanded = False
        self._sys = SystemSampler()
        self._files_batch: Optional[Tuple[Tuple[str, ...], float]] = None     # (names, wall when job 1 began)
        self._reset_state()
        atexit.register(self._atexit)

    # -- state --
    def _reset_state(self) -> None:
        self._job: Dict[str, Any] = {}
        self._old_run: Optional[float] = None
        self._profile: Optional[Dict[str, Any]] = None
        self._started: Optional[float] = None
        self._started_wall: Optional[float] = None
        self._s1 = {"state": PENDING, "steps": [], "since": None, "ended": None}
        self._s4 = {"state": PENDING, "steps": [], "since": None, "ended": None, "ok": None, "walls": {}}
        self._ema: Dict[str, AdaptiveEma] = {}
        self._ring: Deque[Tuple[float, Dict[str, Tuple[float, int]], int]] = deque(maxlen=400)
        self._bars: List[Any] = []
        self._details: Any = None                         # the open details file of a live job
        self._shown: Counter = Counter()
        self._in_traceback: Dict[int, bool] = {}          # thread printing one -> is it shown
        self._last_states: Dict[str, str] = {}
        self._last_log = 0.0
        self._marks: Dict[str, float] = {}
        self._last_bar: Optional[Tuple[int, Optional[int], bool]] = None  # count, total, chunk writes
        self._lat_cache: Tuple[Dict[str, Optional[float]], Optional[Dict[str, Any]], int] = (
            {**{c[0]: None for c in LATENCY_COLUMNS}, "other": None}, None, 0)
        self._detail_telemetry = False
        self._throttle_mode = False
        self._flash_message = None
        self._flash_message_expiry = 0.0
        self._batch_src: Optional[Dict[str, Any]] = None
        self._batch_src_at = -1e9
        self._batch_sig: Optional[Tuple[Any, ...]] = None
        self._batch_rows_logged = False

    BATCH_EVERY_S = 1.0            # how often the queue's job list is re-read

    @property
    def active(self) -> bool:
        return self._active

    # -- lifecycle --
    def begin_job(self, job: Optional[Dict[str, Any]] = None, profile: Optional[Dict[str, Any]] = None) -> None:
        if self._active:                                  # before taking the lock: end_job joins the thread that needs it
            self.end_job(ok=False, _quiet=True)
        with self._lock:
            self._mode = mode()
            if self._mode == "off":
                return
            if self._mode == "live" and not _enable_windows_vt():
                self._mode = "log"
            self._reset_state()
            self._job = dict(job or {})
            from roop import stage_telemetry
            self._old_run = stage_telemetry.progress_view()["started"]
            self._profile = profile
            self._started, self._started_wall = self._clock(), self._wall()
            files = self._job.get("batch_files")
            if files:
                key = tuple(str(f) for f in files)
                if self._files_batch is None or self._files_batch[0] != key or int(self._job.get("batch_index") or 1) == 1:
                    self._files_batch = (key, self._started_wall)
            self._s1.update(state=RUNNING, since=self._started)
            color = self._mode == "live" and _color_on()
            try:
                live = self._mode == "live"
                if live:
                    self._open_details(profile)
                if profile:
                    lines = render_profile(profile, color=live, width=self._cols() - 1)
                    self._print_plain([ln if color else strip_ansi(ln) for ln in lines])
                self._active = True
                if self._mode == "live":
                    self._term = _LiveTerminal(sys.stdout, self._keep if self._details else None)
                    self._term.install()
                self._stop.clear()
                self._tick()
                self._thread = threading.Thread(target=self._loop, name="terminal_dashboard", daemon=True)
                self._thread.start()
                if self._mode == "live":
                    self._start_key_listener()
            except Exception:
                # Half-started is worse than not started: put stdout/stderr back and report inactive, then let the
                # facade's guard record why.
                if self._term is not None:
                    self._term.uninstall([])
                    self._term = None
                self._close_details()
                self._active = False
                raise

    def end_job(self, ok: bool = True, _quiet: bool = False) -> None:
        with self._lock:
            if not self._active:
                return
            self._stop.set()
            self._stop_key_listener()
            t = self._thread
        if t is not None and t is not threading.current_thread() and t.is_alive():
            t.join(timeout=2.0)
        with self._lock:
            self._tick(final=True, ok=ok, emit=not _quiet)
            snap = dict(self._snap, active=False, ok=bool(ok), finished_at=self._wall())
            self._snap = snap
            self._record_history(snap, ok)
            leave = [] if _quiet else self._final_lines(snap)
            if self._term is not None:
                self._term.uninstall(leave)
                self._term = None
            elif leave:
                self._print_plain(leave)
            self._close_details()
            self._active = False
            self._thread = None

    # -- the details file and the filter in front of the screen --
    def _open_details(self, profile: Optional[Dict[str, Any]]) -> None:
        try:
            os.makedirs(os.path.dirname(DETAILS_LOG), exist_ok=True)
            if os.path.exists(DETAILS_LOG) and os.path.getsize(DETAILS_LOG) > DETAILS_LOG_MAX:
                os.replace(DETAILS_LOG, DETAILS_LOG + ".1")
            self._details = open(DETAILS_LOG, "a", encoding="utf-8", errors="replace", buffering=1)
        except OSError as exc:                            # no file: `_keep` is not installed and every line stays on the screen
            _swallowed("roop/terminal_dashboard.py:details_log", exc, "nothing is hidden from the terminal")
            return
        self._log(f"===== {time.strftime('%Y-%m-%d')} {self._job.get('label') or self._job.get('job_id') or 'render'} =====")
        for ln in render_profile(profile, color=False) if profile else ():
            self._log(ln)

    def _close_details(self) -> None:
        f, self._details = self._details, None
        if f is not None:
            f.close()

    def _log(self, text: str) -> None:
        if self._details is not None:
            try:
                self._details.write(f"{fmt_clock(self._wall())} {text}\n")
            except (OSError, ValueError) as exc:          # ValueError: closed by the end of the job
                _swallowed("roop/terminal_dashboard.py:details_write", exc, "a line is missing in the details file")

    def _keep(self, line: str) -> Optional[str]:
        """What of one printed line the screen shows; the details file gets all of it."""
        text = strip_ansi(line).rstrip().rpartition("\r")[2]
        if not text.strip():
            return None
        self._log(text)
        if self._detail_telemetry:
            return line
        me, last = threading.get_ident(), False
        if text.startswith("Traceback "):
            self._shown["Traceback"] += 1
            self._in_traceback[me] = self._shown["Traceback"] <= REPEAT_MAX
        if me in self._in_traceback:
            last = not text[0].isspace() and not text.startswith("Traceback ")      # the exception itself
            if not last:
                return text if self._in_traceback[me] else None
            del self._in_traceback[me]
        text = text.strip()
        if not last and (not _SHOW.search(text) or _HIDE.search(text)):
            return None
        key = re.sub(r"\d+", "#", text)
        self._shown[key] += 1
        if self._shown[key] > REPEAT_MAX:
            return None
        error = last or _ERROR.search(text)
        out = f"  {GRAY}{fmt_clock(self._wall())}{RESET}  {RED + '✖' if error else GOLD + '!'}{RESET}  {text}"
        if self._shown[key] == REPEAT_MAX:
            out += f" {GRAY}(more of these: only in the log){RESET}"
        if not error:
            out = truncate_visible(out, self._cols() - 1)
        return out if _color_on() else strip_ansi(out)

    HISTORY_MAX = 1000

    def _record_history(self, snap: Dict[str, Any], ok: bool) -> None:
        """One finished job's numbers, for the batch panel's later rows (the queue keeps no frame counts)."""
        try:
            s3 = (snap.get("stages") or {}).get("S3") or {}
            wall = snap.get("finished_at") or self._wall()
            rec = {"ok": bool(ok), "elapsed_s": _r(wall - self._started_wall, 1) if self._started_wall else None,
                   "frames": s3.get("done") if s3.get("state") not in (None, PENDING) else None,
                   "frames_total": s3.get("total"), "fps_avg": (s3.get("detail") or {}).get("fps_avg"),
                   "short_by": (s3.get("detail") or {}).get("short_by"), "finished_at": _r(wall, 1)}
            jid = self._job.get("job_id") or self._job.get("id")
            if jid:
                self._history[str(jid)] = rec
            if self._job.get("label"):
                self._history["file:" + str(self._job["label"])] = rec
            while len(self._history) > self.HISTORY_MAX:
                self._history.pop(next(iter(self._history)))
        except Exception as exc:
            _swallowed("roop/terminal_dashboard.py:history", exc, "job left out of the batch history")

    def _atexit(self) -> None:
        # Quiet: the process is going away mid-job, so the only thing owed is a terminal that is usable again (cursor
        # shown, stdout/stderr unwrapped) - not another set of status lines in the middle of a traceback.
        try:
            if self._active:
                self.end_job(ok=False, _quiet=True)
        except Exception as exc:
            _swallowed("roop/terminal_dashboard.py:atexit", exc, "dashboard not closed at exit")

    @staticmethod
    def _cols() -> int:
        return max(60, shutil.get_terminal_size((120, 30)).columns)

    def _print_plain(self, lines: List[str]) -> None:
        term = self._term                                 # end_job may clear it meanwhile
        if term is not None:
            for ln in lines:
                self._log(strip_ansi(ln))
            term.print_above(lines)
            return
        for ln in lines:
            try:
                print(ln, flush=True)
            except UnicodeEncodeError:
                enc = getattr(sys.stdout, "encoding", None) or "ascii"
                print(ln.encode(enc, "replace").decode(enc, "replace"), flush=True)

    def _loop(self) -> None:
        while not self._stop.wait(self.TICK_S):
            try:
                self._tick()
            except Exception as exc:
                _swallowed("roop/terminal_dashboard.py:tick", exc, "dashboard skipped one repaint")

    # -- interactive key listener --
    def _set_flash_message(self, msg: str, duration: float = 3.5) -> None:
        with self._lock:
            self._flash_message = msg
            self._flash_message_expiry = self._wall() + duration

    def _start_key_listener(self) -> None:
        if self._mode != "live":
            return
        if not (sys.stdin and hasattr(sys.stdin, "isatty") and sys.stdin.isatty()):
            return
        if self._input_thread is not None and self._input_thread.is_alive():
            return
        self._input_thread = threading.Thread(target=self._key_listener_loop, name="terminal_hotkeys", daemon=True)
        self._input_thread.start()

    def _stop_key_listener(self) -> None:
        t = self._input_thread
        self._input_thread = None
        if t is not None and t is not threading.current_thread() and t.is_alive():
            t.join(timeout=0.5)

    def _key_listener_loop(self) -> None:
        old_termios = None
        fd = None
        if sys.platform != "win32":
            try:
                import termios, tty
                fd = sys.stdin.fileno()
                old_termios = termios.tcgetattr(fd)
                tty.setcbreak(fd)
            except Exception as exc:
                _swallowed("terminal_dashboard:posix_cbreak", exc, "posix cbreak skipped")
        try:
            while not self._stop.is_set():
                key = self._poll_key(fd)
                if key:
                    self.handle_key(key)
                if self._stop.wait(0.05):
                    break
        finally:
            if old_termios is not None and fd is not None:
                try:
                    import termios
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_termios)
                except Exception as exc:
                    _swallowed("terminal_dashboard:restore_termios", exc)

    def _poll_key(self, fd: Optional[int] = None) -> Optional[str]:
        if sys.platform == "win32":
            try:
                import msvcrt
                if msvcrt.kbhit():
                    ch = msvcrt.getch()
                    if ch in (b"\x00", b"\xe0"):
                        if msvcrt.kbhit():
                            msvcrt.getch()
                        return None
                    return ch.decode("utf-8", errors="ignore")
            except Exception as exc:
                _swallowed("terminal_dashboard:poll_key_win", exc)
                return None
        elif fd is not None:
            try:
                import select
                r, _, _ = select.select([fd], [], [], 0.0)
                if r:
                    return sys.stdin.read(1)
            except Exception as exc:
                _swallowed("terminal_dashboard:poll_key_posix", exc)
                return None
        return None

    def handle_key(self, key: str) -> Optional[str]:
        if not key:
            return None
        k = key.lower()
        if k == 'p':
            return self._handle_pause_resume()
        elif k == 's':
            return self._handle_debug_snapshot()
        elif k == 'd':
            return self._handle_toggle_detail()
        elif k == 't':
            return self._handle_toggle_throttle()
        elif k == 'q':
            return self._handle_graceful_quit()
        elif k == 'b':
            return self._handle_toggle_batch()
        return None

    def _handle_toggle_batch(self) -> str:
        self._batch_expanded = not self._batch_expanded
        msg = f"Batch list: {'all jobs' if self._batch_expanded else 'the next jobs'}"
        self._set_flash_message(msg)
        return msg

    def _handle_pause_resume(self) -> str:
        try:
            pr = sys.modules.get("roop.procmgr_runtime")
            if pr is None:
                from roop import procmgr_runtime as pr
            snap = pr.pause_controller.snapshot()
            if snap["requested"] or snap["acknowledged"]:
                pr.pause_controller.resume()
                try:
                    import roop.globals as g
                    g.pause = False
                except Exception as exc:
                    _swallowed("terminal_dashboard:pause_flag", exc)
                msg = "RESUMED."
            else:
                pr.pause_controller.request()
                try:
                    import roop.globals as g
                    g.pause = True
                except Exception as exc:
                    _swallowed("terminal_dashboard:pause_flag", exc)
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception as exc:
                    _swallowed("terminal_dashboard:cuda_cache", exc)
                try:
                    from roop.buffer_pool import release_frame_buffer_pools
                    release_frame_buffer_pools()
                except Exception as exc:
                    _swallowed("terminal_dashboard:release_pools", exc)
                msg = "PAUSED. The graphics card memory it can spare is free. P goes on."
            self._set_flash_message(msg)
            return msg
        except Exception as exc:
            _swallowed("terminal_dashboard:pause_key", exc, "pause hotkey failed")
            return f"Error: {exc}"

    def _handle_debug_snapshot(self) -> str:
        try:
            from roop import debug_snapshot
            s3_done = int(self._snap.get("stages", {}).get("S3", {}).get("done") or 0)
            png_path, json_path = debug_snapshot.dump_snapshot(frame_idx=s3_done)
            msg = f"Debug picture of frame {s3_done} saved: {os.path.basename(png_path)}"
            self._set_flash_message(msg)
            return msg
        except Exception as exc:
            _swallowed("terminal_dashboard:snapshot_key", exc, "snapshot hotkey failed")
            return f"Error: {exc}"

    def _handle_toggle_detail(self) -> str:
        self._detail_telemetry = not self._detail_telemetry
        msg = "Details ON: timings, and every message as it comes" if self._detail_telemetry else "Details OFF"
        self._set_flash_message(msg)
        return msg

    def _handle_toggle_throttle(self) -> str:
        self._throttle_mode = not self._throttle_mode
        try:
            import roop.globals as g
            g.throttle_mode = self._throttle_mode
            g.throttle_delay_s = 0.05 if self._throttle_mode else 0.0
        except Exception as exc:
            _swallowed("terminal_dashboard:throttle_flag", exc)
        msg = "Slow mode ON: cooler and quieter, but slower" if self._throttle_mode else "Slow mode OFF: full speed"
        self._set_flash_message(msg)
        return msg

    def _handle_graceful_quit(self) -> str:
        msg = "Saving what is done, then closing."
        self._set_flash_message(msg)
        try:
            import roop.globals as g
            g.quit_requested = True
            pr = sys.modules.get("roop.procmgr_runtime")
            if pr:
                pr.pause_controller.request()
            from roop import segment_writer
            segment_writer.flush_active_writer()
            receipt = {
                "job_id": self._job.get("id") or self._job.get("job_id") or "swap_job",
                "status": "CHECKPOINT_SAVED",
                "timestamp": time.time(),
                "exit_code": 0,
                "checkpoint": self._snap.get("stages", {}).get("S3", {}),
            }
            logs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
            receipt_path = os.path.join(logs_dir, ".checkpoint.json")
            os.makedirs(logs_dir, exist_ok=True)
            with open(receipt_path + ".tmp", "w", encoding="utf-8") as fh:
                json.dump(receipt, fh, indent=2)
            os.replace(receipt_path + ".tmp", receipt_path)
            self.end_job(ok=False)                        # saved, not finished
            if os.environ.get("ROOP_REACT_CLIENT") != "1" and not os.environ.get("PYTEST_CURRENT_TEST"):
                sys.exit(0)
        except Exception as exc:
            _swallowed("terminal_dashboard:quit_key", exc, "quit hotkey failed")
        return msg

    # -- hooks (called by the pipeline; each is cheap) --
    def s1_step(self, name: str) -> None:
        with self._lock:
            if self._active and name not in self._s1["steps"]:
                self._s1["steps"].append(name)

    def s1_finish(self) -> None:
        with self._lock:
            if self._active and self._s1["state"] == RUNNING:
                self._s1.update(state=DONE, ended=self._clock())

    def s4_begin(self) -> None:
        with self._lock:
            if self._active and self._s4["state"] == PENDING:
                self._s4.update(state=RUNNING, since=self._clock())

    def s4_step(self, name: str, wall_s: Optional[float] = None) -> None:
        with self._lock:
            if self._active:
                if self._s4["state"] == PENDING:
                    self._s4.update(state=RUNNING, since=self._clock())
                if name not in self._s4["steps"]:
                    self._s4["steps"].append(name)
                if wall_s is not None:
                    self._s4["walls"][name] = wall_s

    def s4_end(self, ok: bool = True) -> None:
        with self._lock:
            if self._active and self._s4["state"] in (PENDING, RUNNING):
                for n in S4_STEPS:
                    if ok and n not in self._s4["steps"]:
                        self._s4["steps"].append(n)
                self._s4.update(state=DONE if ok else FAILED, ended=self._clock(), ok=ok,
                                since=self._s4["since"] or self._clock())

    def attach_bar(self, bar: Any) -> None:
        with self._lock:
            if self._active and bar not in self._bars:
                self._bars.append(bar)

    def detach_bar(self, bar: Any) -> None:
        with self._lock:
            if bar in self._bars:
                self._bars.remove(bar)
                if str(getattr(bar, "desc", "")).startswith("Processing"):
                    self._last_bar = (int(getattr(bar, "n", 0) or 0), getattr(bar, "total", None),
                                      getattr(bar, "writes_in_chunks", False) is True)

    # -- the snapshot --
    def snapshot(self) -> Dict[str, Any]:
        return self._snap

    def _paused(self) -> bool:
        pr = sys.modules.get("roop.procmgr_runtime")
        if pr is None:
            return False
        try:
            return bool(pr.pause_controller.snapshot().get("acknowledged"))
        except Exception as exc:
            _swallowed("roop/terminal_dashboard.py:paused", exc, "pause state read as not paused")
            return False

    def _ema_for(self, key: str) -> AdaptiveEma:
        return self._ema.setdefault(key, AdaptiveEma())

    def _stage_dict(self, sid: str, state: str, *, pct: Optional[float], done: Optional[float], total: Optional[float],
                    unit: str, since: Optional[float], ended: Optional[float], ema: Optional[AdaptiveEma],
                    now: float, wall: float, paused: bool, detail: Dict[str, Any],
                    rate_done: Optional[int] = None) -> Dict[str, Any]:
        elapsed = None if since is None else max(0.0, (ended if ended is not None else now) - since)
        eta_s = rate = None
        if ema is not None and state == RUNNING:
            if paused:
                ema.pause()
            elif done is not None:
                ema.update(now, float(done if rate_done is None else rate_done))
            rate = ema.rate
            if total and done is not None:
                eta_s = ema.eta(float(total) - float(done))
        return {"id": sid, "name": STAGE_NAME[sid], "title": STAGE_TITLE[sid], "state": state,
                "pct": _r(pct, 1), "done": None if done is None else int(done), "total": None if total is None else int(total),
                "unit": unit, "elapsed_s": _r(elapsed, 1), "rate": _r(rate, 1), "paused": bool(paused and state == RUNNING),
                "eta_s": None if eta_s is None else int(round(eta_s)),
                "eta_at": None if eta_s is None else _r(wall + eta_s, 0), "detail": detail}

    def _tick(self, final: bool = False, ok: bool = True, emit: bool = True) -> None:
        from roop import stage_telemetry as st
        with self._lock:
            now, wall = self._clock(), self._wall()
            paused = self._paused()
            view = st.progress_view()
            old = view["started"] is not None and view["started"] == self._old_run     # the video before this one
            if old:
                view = dict(view, stages={}, total_frames=0, scene_cuts=None, skipped_frames_pct=None)
            tel = view["stages"]
            S1n, S2n, S3n = st.STAGE_1_SPARSE_PRESCAN, st.STAGE_2_ACTIVE_PREPASS, st.STAGE_3_MAIN_SWAP
            if self._s1["state"] == RUNNING and any(tel.get(n, {}).get("state") in (RUNNING, DONE, RESTORED, FAILED)
                                                    for n in (S1n, S2n, S3n)):
                self._s1.update(state=DONE, ended=now)
            if final and self._s1["state"] == RUNNING:
                self._s1.update(state=DONE if ok else FAILED, ended=now)

            def wall_to_mono(t: Optional[float]) -> Optional[float]:
                return None if t is None else now - (wall - t)

            # S1: named steps
            n1 = len(self._s1["steps"])
            s1_done = self._s1["state"] in (DONE, FAILED)
            stage1 = self._stage_dict("S1", self._s1["state"], pct=100.0 if self._s1["state"] == DONE else 100.0 * n1 / len(S1_STEPS),
                                      done=len(S1_STEPS) if self._s1["state"] == DONE else n1, total=len(S1_STEPS), unit="steps",
                                      since=self._s1["since"], ended=self._s1["ended"], ema=None, now=now, wall=wall, paused=paused,
                                      detail={"steps": list(self._s1["steps"])})
            # S2: registry stages 1 + 2
            s3_started = tel.get(S3n, {}).get("state") in (RUNNING, DONE, RESTORED, FAILED)
            subs = []
            for key, label, unit in ((S1n, "Pre-scan", "samples"), (S2n, "Tracking", "frames")):
                s = tel.get(key)
                if s is None or s["state"] == SKIPPED or (s["state"] == PENDING and s3_started):
                    continue
                subs.append((key, label, unit, s))
            running = next((x for x in subs if x[3]["state"] == RUNNING), None)
            failed = next((x for x in subs if x[3]["state"] == FAILED), None)
            if not subs:
                s2_state = SKIPPED if s3_started else PENDING
            elif failed:
                s2_state = FAILED
            elif running:
                s2_state = RUNNING
            elif all(x[3]["state"] in (DONE, RESTORED) for x in subs):
                s2_state = DONE
            else:
                s2_state = PENDING if not any(x[3]["state"] in (DONE, RESTORED) for x in subs) else RUNNING
            if self._job.get("mode") == "image":          # no scan, no tracking, no container to finalize
                s2_state = SKIPPED
            phase = failed or running or next((x for x in reversed(subs) if x[3]["state"] in (DONE, RESTORED)), None)
            label = done = total = since = ended = ema2 = None
            unit, pct = "frames", None if s2_state == SKIPPED else 0.0
            if phase is not None and s2_state != SKIPPED:
                key, label, unit, s = phase
                label = s.get("phase") or label
                done, total = s["done"], s["total"]
                since, ended = wall_to_mono(s["since"]), wall_to_mono(s["ended"])
                if s2_state == DONE:
                    # While running, keep the active phase's start so rate/ETA stay accurate;
                    # once S2 finishes, span from the first sub-stage so Pre-scan time isn't lost.
                    sub_starts = [wall_to_mono(sub_s["since"]) for _, _, _, sub_s in subs if sub_s.get("since") is not None]
                    since = min((t for t in sub_starts if t is not None), default=since)
                if s["state"] in (DONE, RESTORED):
                    pct = 100.0
                elif total:
                    pct = min(100.0, 100.0 * done / total)
                if s["state"] == RUNNING:
                    ema2 = self._ema_for(f"S2:{key}:{label}")          # each pass has a speed of its own
            stage2 = self._stage_dict(
                "S2", s2_state, pct=pct, done=done, total=total, unit=unit,
                since=since, ended=ended, ema=ema2, now=now, wall=wall, paused=paused,
                detail={"phase": label, "scene_cuts": view.get("scene_cuts"),
                        "face_free_bypass_pct": view.get("skipped_frames_pct")})
            if label:
                stage2["name"] = label
            # S3: retired frames (writer-accepted) first, the attached bar's processed count until one is retired
            # An image job (and a frame-folder render) has no registry Stage 3: its 'Processing' bar is the only counter.
            s3 = tel.get(S3n)
            retired = 0 if old else st.retired_total()
            bar = next((b for b in self._bars if str(getattr(b, "desc", "")).startswith("Processing")), None)
            if s3 is not None:
                s3_state = s3["state"]
            elif bar is not None:
                s3_state = RUNNING
            elif self._last_bar is not None:
                s3_state = DONE if ok or not final else FAILED
            else:
                s3_state = PENDING
            if bar is not None:
                bar_n = int(getattr(bar, "n", 0) or 0)
                bar_total = getattr(bar, "total", None)
                chunk_writes = getattr(bar, "writes_in_chunks", False) is True
            else:
                bar_n, bar_total, chunk_writes = self._last_bar or (0, None, False)
            total3 = (s3["total"] if s3 and s3["total"] else None) or view.get("total_frames") or bar_total
            # Workers complete frames throughout a stabilization chunk. The writer
            # receives it after it settles, so its count measures output progress
            # while the workers' count supplies the live pace.
            writer_count = retired > 0 or chunk_writes
            if writer_count:
                done3, basis = retired, "retired"
            else:
                done3, basis = (bar_n or (s3["done"] if s3 else 0)), "processed"
            if s3 is not None and s3_state in (DONE, RESTORED) and total3 and not writer_count:
                done3 = max(done3, total3)                # a restored/finished stage that never retired a frame here
            # `leave()` forces the registry's own counter to its total, so a stage that ended SHORT would read 100% beside
            # "300/600". The terminal shows what the writer accepted: a frame short of the expectation is printed as such.
            short_by = 0
            if s3_state == PENDING:
                pct3 = 0.0
            elif s3 is not None and s3_state == RESTORED:
                pct3 = 100.0
            elif s3 is not None and s3_state == DONE and not writer_count:
                pct3 = 100.0                                    # a path that never reports writes: nothing to contradict it
            else:
                pct3 = 100.0 * done3 / total3 if total3 else 0.0
                if s3_state == DONE and total3 and done3 < total3:
                    short_by = int(total3 - done3)
            since3 = wall_to_mono(s3["since"]) if s3 and s3["since"] else (self._marks.setdefault("s3_bar", now) if s3_state != PENDING else None)
            ended3 = wall_to_mono(s3["ended"]) if s3 and s3["ended"] else (now if s3 is None and s3_state in (DONE, FAILED) else None)
            span3 = None if since3 is None else (ended3 if ended3 is not None else now) - since3
            stage3 = self._stage_dict("S3", s3_state, pct=pct3, done=done3, total=total3, unit="frames", since=since3, ended=ended3,
                                      ema=self._ema_for("S3:processed" if chunk_writes else "S3"),
                                      now=now, wall=wall, paused=paused, rate_done=bar_n if chunk_writes else None,
                                      detail={"fps_basis": basis, "rate_basis": "processed" if chunk_writes else basis,
                                              "short_by": short_by,
                                              "fps_avg": _r(done3 / span3, 1) if span3 and span3 > 0 and done3 else None})
            # S4: named steps
            n4 = len(self._s4["steps"])
            s4_state = SKIPPED if (self._job.get("mode") == "image" and self._s4["state"] == PENDING) else self._s4["state"]
            stage4 =self._stage_dict("S4", s4_state, pct=100.0 if s4_state == DONE else (100.0 * n4 / len(S4_STEPS) if s4_state != PENDING else 0.0),
                                      done=len(S4_STEPS) if s4_state == DONE else n4, total=len(S4_STEPS), unit="steps",
                                      since=self._s4["since"], ended=self._s4["ended"], ema=None, now=now, wall=wall, paused=False,
                                      detail={"steps": list(self._s4["steps"]), "walls_s": {k: _r(v, 2) for k, v in self._s4["walls"].items()},
                                              "ok": self._s4["ok"]})
            stages = {"S1": stage1, "S2": stage2, "S3": stage3, "S4": stage4}
            if final and not ok:                          # a stop or a crash: nobody told the running stage that it is over
                for s in stages.values():
                    if s["state"] == RUNNING:
                        s["state"] = FAILED
            current = next((k for k in ("S4", "S3", "S2", "S1") if stages[k]["state"] == RUNNING), None)
            self._snap = {"schema": SCHEMA, "active": True, "mode": self._mode, "updated_at": _r(wall, 2),
                          "job": {**self._job, "started_at": _r(self._started_wall, 1)}, "has_profile": self._profile is not None,
                          "current": current, "stages": stages, "telemetry": self._telemetry(now, view, retired, s3_state == RUNNING)}
            self._snap["batch"] = _safe(lambda: self._batch_view(now, wall, stages, current, final, ok), None, "batch")
            self._snap["system"] = _safe(lambda: self._sys.sample(now), None, "system")
            self._snap["engine_build"] = _safe(self._engine_build, None, "engine_build")
            if self._profile is not None:
                self._snap["profile"] = self._profile
            if emit:
                self._emit(final)

    @staticmethod
    def _engine_build() -> Optional[Dict[str, Any]]:
        """The TensorRT engine being built right now: minutes in which no frame counter moves."""
        ps = sys.modules.get("roop.pipeline_status")
        got = ps and next((a for a in ps.snapshot(0)["active"] if a["kind"] == ps.STAGE_COMPILING_TRT), None)
        return {"model": str(got.get("model") or "a model"), "since": _r(got["since"], 0)} if got else None

    # -- batch --
    def _files_source(self) -> Optional[Dict[str, Any]]:
        """`core.batch_process` with several videos: the ordered names on the job, states from the position."""
        files = self._job.get("batch_files")
        if not files or len(files) < 2:
            return None
        idx = int(self._job.get("batch_index") or 1)
        jobs = []
        for i, name in enumerate(files, 1):
            name = str(name)
            rec = self._history.get("file:" + name) if i < idx else None
            if i < idx:
                state = "COMPLETED" if (rec is None or rec.get("ok")) else "FAILED"
            elif i == idx:
                state = "PROCESSING"
            else:
                state = "QUEUED"
            jobs.append({"id": None, "name": name, "state": state, "started": None,
                         "finished": rec.get("finished_at") if rec else None})
        return {"source": "files", "jobs": jobs, "current": None,
                "run_started": self._files_batch[1] if self._files_batch else None}

    def _batch_view(self, now: float, wall: float, stages: Dict[str, Any], current: Optional[str],
                    final: bool, ok: bool) -> Optional[Dict[str, Any]]:
        src = None
        if _batch_source is not None:
            if self._batch_src is None or final or now - self._batch_src_at >= self.BATCH_EVERY_S:
                self._batch_src_at = now
                try:
                    got = _batch_source()
                except Exception as exc:
                    _swallowed("roop/terminal_dashboard.py:batch_source", exc, "queue left out of the batch panel")
                    got = None
                if not (isinstance(got, dict) and got.get("busy")):       # busy = keep the last list, do not wait
                    self._batch_src = got
            src = self._batch_src
        if not src or not src.get("jobs"):
            src = self._files_source()
        if not src:
            return None
        s3 = stages["S3"]
        s = stages.get(current) if current else None
        if s3["state"] in (DONE, RESTORED) or stages["S4"]["state"] in (RUNNING, DONE):
            job_frac = 1.0 if (stages["S4"]["state"] == DONE or s3["state"] in (DONE, RESTORED)) else 0.99
        elif s3["state"] == RUNNING and s3.get("pct") is not None:
            job_frac = s3["pct"] / 100.0
        else:
            job_frac = 0.0
        tgt = (self._profile or {}).get("target") or {}
        live = {"stage": current, "stage_title": STAGE_TITLE.get(current) if current else None,
                "pct": s["pct"] if s else None,
                "frames_done": s3["done"] if s3["state"] != PENDING else None,
                "frames_total": s3["total"] or tgt.get("frames"),
                "fps": s3["rate"] if s3["state"] == RUNNING else (s3.get("detail") or {}).get("fps_avg"),
                "eta_s": s["eta_s"] if s else None,
                "elapsed_s": _r(wall - self._started_wall, 1) if self._started_wall else None,
                "job_frac": job_frac}
        return build_batch_view(src, self._history, wall, live)

    def _telemetry(self, now: float, view: Dict[str, Any], retired: int, s3_running: bool) -> Dict[str, Any]:
        from roop import stage_telemetry as st
        # The split is a trailing window over Stage 3 only. Once Stage 3 ends the last window is KEPT (a final line that
        # blanked its own split would hide the one number worth reading after a run).
        lat, bottleneck, frames = self._lat_cache
        if s3_running:
            totals = st.ops_totals()
            if self._ring and retired < self._ring[-1][2]:    # a new Stage 3 cleared the counters
                self._ring.clear()
            self._ring.append((now, totals, retired))
            base = self._ring[0]
            for entry in self._ring:
                if entry[0] >= now - self.WINDOW_S:
                    break
                base = entry
            lat, bottleneck, frames = self._window_split(base)
            self._lat_cache = (lat, bottleneck, frames)
        ss = view.get("smart_skip") or {}
        vram = st.vram_view()
        return {"window_s": self.WINDOW_S, "frames": int(frames), "basis": LATENCY_BASIS, "latency_ms": lat, "bottleneck": bottleneck,
                "hit_rates": {"smart_skip_roi_reused_pct": None if ss.get("smart_skip_enabled") is False and not ss.get("smart_skip_faces")
                              else _r(ss.get("smart_skip_ratio_pct"), 1),
                              "smart_skip_enabled": ss.get("smart_skip_enabled"),
                              "stage2_face_free_skipped_pct": _r(view.get("skipped_frames_pct"), 1),
                              "vram_allocated_gb": _r(vram.get("allocated_gb"), 2), "vram_peak_gb": _r(vram.get("peak_gb"), 2),
                              "vram_total_gb": _r(vram.get("total_gb"), 2)},
                "queues": self._queues(s3_running)}

    @staticmethod
    def _queues(s3_running: bool) -> Optional[Dict[str, Any]]:
        """Decode / GPU / Encode fill and the verdict, from the pipeline monitor's own sampler (None until a frame finished).

        Kept after Stage 3 ends, like the latency split: the last window's verdict is the one worth reading."""
        from roop import pipeline_monitor
        view = pipeline_monitor.levels_view()
        if view is None:
            return None
        view["live"] = bool(s3_running)
        view.pop("updated_at", None)             # a wall-clock stamp would make every tick a "change"
        return view

    def _window_split(self, base: Tuple[float, Dict[str, Tuple[float, int]], int]):
        """(latency_ms by column, bottleneck, frames) between `base` and the newest ring entry."""
        lat: Dict[str, Optional[float]] = {c[0]: None for c in LATENCY_COLUMNS}
        lat["other"] = None
        bottleneck = None
        frames = 0
        if self._ring:
            _, t1, r1 = self._ring[-1]
            _, t0, r0 = base
            frames = max(0, r1 - r0)
            secs: Dict[str, float] = {c[0]: 0.0 for c in LATENCY_COLUMNS}
            secs["other"] = 0.0
            for name, (s_end, _calls) in t1.items():
                if name.startswith(_IGNORED_OPS) or name in _IGNORED_OPS:
                    continue
                d = max(0.0, s_end - t0.get(name, (0.0, 0))[0])
                secs[_COLUMN_OF.get(name, "other")] += d
            total_s = sum(secs.values())
            if frames > 0:
                lat = {k: _r(1000.0 * v / frames, 1) for k, v in secs.items()}
                if total_s > 0:
                    col, top = max(((c[0], secs[c[0]]) for c in LATENCY_COLUMNS), key=lambda x: x[1])
                    if top > 0:
                        share = 100.0 * top / total_s
                        bottleneck = {"stage": col, "label": next(c[1] for c in LATENCY_COLUMNS if c[0] == col),
                                      "share_pct": _r(share, 0), "severity": "red" if share >= 60.0 else "yellow"}
        return lat, bottleneck, frames

    # -- painting --
    def _emit(self, final: bool) -> None:
        snap = self._snap
        states = {k: v["state"] for k, v in snap["stages"].items()}
        prev, changed = self._last_states, states != self._last_states
        self._last_states = states
        if self._mode == "live" and self._term is not None:
            color = _color_on()
            footer = None
            if not final:
                msg = self._flash_message if self._wall() < self._flash_message_expiry else None
                footer = render_hotkey_footer(
                    paused=self._paused(),
                    throttle=self._throttle_mode,
                    detailed=self._detail_telemetry,
                    color=color,
                    width=_Box(self._cols() - 1).inner,
                    message=msg,
                    batch=bool(snap.get("batch")),
                    batch_expanded=self._batch_expanded,
                )
            self._term.set_lines(compose_live_lines(snap, color=color, width=self._cols() - 1, height=self._rows(),
                                                    detailed=self._detail_telemetry, footer=footer,
                                                    batch_rows=self._batch_row_cap()))
        elif self._mode == "log":
            t = self._clock()
            batch = snap.get("batch")
            sig = None if not batch else (tuple(sorted(batch["counts"].items())), batch.get("current_pos"))
            batch_moved = sig != self._batch_sig
            self._batch_sig = sig
            if final or changed or batch_moved or t - self._last_log >= self.LOG_EVERY_S:
                self._last_log = t
                running = tuple(k for k, v in snap["stages"].items() if v["state"] == RUNNING)
                moved = tuple(k for k, v in snap["stages"].items() if v["state"] != prev.get(k))
                lines = render_log_lines(snap, None if final else tuple(dict.fromkeys(running + moved)))
                stamp = fmt_clock(snap.get("updated_at"))
                if batch:
                    lines += render_batch_log_lines(batch, stamp, rows=not self._batch_rows_logged)
                    self._batch_rows_logged = True
                sys_line = render_system_log_line(snap.get("system"), stamp) if running else ""
                if sys_line:
                    lines.append(sys_line)
                self._print_plain(lines)

    @staticmethod
    def _rows() -> int:
        return max(10, shutil.get_terminal_size((120, 30)).lines - 1)

    def _batch_row_cap(self) -> int:
        if self._batch_expanded:
            return 200
        try:
            return max(1, int(os.environ.get("ROOP_DASHBOARD_BATCH_ROWS", "8")))
        except ValueError:
            return 8

    def _final_lines(self, snap: Dict[str, Any]) -> List[str]:
        if self._mode == "live":
            color = _color_on()
            # Left in the scrollback after every job: keep the batch to its two summary lines, or a 30-job queue
            # would print its whole table 30 times. The full table is printed once, when the queue ends.
            return compose_live_lines(snap, color=color, width=self._cols() - 1, height=10 ** 6,
                                      footer=f"{GRAY}Full log: {DETAILS_LOG}{RESET}" if self._details else None, batch_rows=0)
        return []                                        # log mode already printed its final lines from the last tick


# ── rendering (pure) ─────────────────────────────────────────────────────────────────────────────────────────────

def _stage_extra(s: Dict[str, Any]) -> str:
    """The `note=` of a log record."""
    d = s["detail"]
    bits: List[str] = []
    if s["id"] == "S2":
        if d.get("scene_cuts") is not None:
            bits.append(f"cuts {d['scene_cuts']}")
        if d.get("face_free_bypass_pct") is not None:
            bits.append(f"face-free {_num(d['face_free_bypass_pct'])}%")
    elif s["id"] == "S3":
        if s["rate"] is not None and d.get("rate_basis") == "processed" and d.get("fps_basis") == "retired":
            bits.append("rate basis processed")
        if d.get("fps_avg") is not None and s["state"] != RUNNING:
            bits.append(f"avg {_num(d['fps_avg'])} fps")
        if d.get("short_by"):
            bits.append(f"SHORT by {_count(d['short_by'])} frames")
        bits.append(f"basis {d.get('fps_basis')}")
    elif d.get("steps"):
        bits.append(", ".join(d["steps"]))
    return " · ".join(bits)


_STATE_MARK = {DONE: ("✔", GREEN), RESTORED: ("✔", GREEN), FAILED: ("✖", RED), SKIPPED: ("–", GRAY), PENDING: ("○", GRAY)}
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_PLAIN_NAME = {"S1": "Read file", "S2": "Find faces", "S3": "Swap faces", "S4": "Save file"}
_PLAIN_TEXT = {
    "S1": "Reading the file", "Pre-scan": "Looking for the parts with faces", "Tracking": "Finding and following every face",
    "Follow people": "Following each person through the video", "Fix hard faces": "Placing covered, blurred and fast-turning faces",
    "S2": "Finding the faces", "S3": "Swapping the faces", "S4": "Joining the parts, adding the sound, checking the result"}


def render_stage_lines(snap: Dict[str, Any], *, color: bool, width: int = 110) -> List[str]:
    """One line per stage, columns lined up. The bar takes the space that is left; a narrow terminal loses columns, the
    note ("not finished", "300 frames missing") last."""
    heads, rows = [], []
    for sid in ("S1", "S2", "S3", "S4"):
        s, d, state = snap["stages"][sid], snap["stages"][sid]["detail"], snap["stages"][sid]["state"]
        mark, mark_c = _STATE_MARK.get(state) or (_SPINNER[int((snap.get("updated_at") or 0) * 4) % 10], GOLD)
        quiet = state in (SKIPPED, PENDING)
        heads.append(f"{mark_c}{mark}{RESET} {GRAY if quiet else STAGE_COLOR[sid] + BOLD}{sid}  {_PLAIN_NAME[sid]:<11}{RESET}")
        if quiet:
            rows.append(None)
            continue
        rate = s["rate"] if state == RUNNING else None if state == RESTORED else d.get("fps_avg")
        note = f"{RED}{_count(d['short_by'])} frames missing{RESET}" if d.get("short_by") else \
            f"{ORANGE}paused{RESET}" if s["paused"] else f"{ORANGE}not finished{RESET}" if state == FAILED else \
            f"{GRAY}kept from last time{RESET}" if state == RESTORED else ""
        rows.append([f"{BOLD}{_num(s['pct']):>5}%{RESET}", fmt_short(s["elapsed_s"]),
                     f"{_num(rate)} {'per s' if s['unit'] == 'samples' else 'fps'}" if rate is not None else "",
                     f"{_count(s['done'])}{'/' + _count(s['total']) if s['total'] else ''} {s['unit']}" if s["done"] or s["total"] else "", note])
    for keep in ((0, 1, 2, 3, 4), (0, 1, 2, 4), (0, 1, 4), (0, 4), (0,)):
        cols = [max((visible_len(r[i]) for r in rows if r), default=0) if i in keep else 0 for i in range(5)]
        bar_w = width - visible_len(heads[0]) - 1 - sum(c + 2 for c in cols if c)
        if bar_w >= 12:
            break
    out = []
    for sid, head, r in zip(("S1", "S2", "S3", "S4"), heads, rows):
        if r is None:
            out.append(f"{head} {GRAY}{'waiting' if snap['stages'][sid]['state'] == PENDING else 'not needed'}{RESET}")
        else:
            out.append(f"{head} {_bar(snap['stages'][sid]['pct'], max(4, bar_w), STAGE_COLOR[sid], True)}"
                       + "".join("  " + pad_visible(x, c, "<" if i == 4 else ">") for i, (x, c) in enumerate(zip(r, cols)) if c))
    return out if color else [strip_ansi(ln) for ln in out]


def render_gauges(sysv: Optional[Dict[str, Any]], width: int) -> str:
    """GPU, VRAM, CPU and RAM as four small meters. A busy GPU or CPU is good news, so only heat and full memory turn red."""
    v = sysv or {}
    cells = []
    if v.get("gpu_util_pct") is not None:
        temp = v.get("gpu_temp_c")
        cells.append(("GPU", v["gpu_util_pct"], SKY, f"{v['gpu_util_pct']:.0f}%" + ("" if temp is None else f" {_load_color(temp, 78, 84)}{temp}°C{RESET}")))
    for label, used, total in (("VRAM", v.get("gpu_mem_used_gb"), v.get("gpu_mem_total_gb")), ("CPU", v.get("cpu_pct"), None),
                               ("RAM", v.get("ram_used_gb"), v.get("ram_total_gb"))):
        if used is not None and label == "CPU":
            cells.append((label, used, SKY, f"{used:.0f}%"))
        elif used is not None and total:
            pct = 100.0 * used / total
            cells.append((label, pct, _load_color(pct, 88, 96), f"{used:.1f}/{total:.0f} GB"))
    if not cells:
        return ""
    room = (width + 3) // len(cells) - 3
    out = []
    for label, pct, col, text in cells:
        bar_w = room - len(label) - visible_len(text) - 2
        out.append(pad_visible(f"{GRAY}{label}{RESET} " + (_bar(pct, bar_w, col, True) + " " if bar_w >= 4 else "") + text, room))
    return "   ".join(out)


def render_hero(snap: Dict[str, Any], width: int, small: bool = False) -> List[str]:
    """Three lines: how far the running stage is in big digits, the file, what happens now in plain words, how long it takes."""
    stages, cur, now = snap["stages"], snap.get("current"), snap.get("updated_at") or 0
    job, s = snap.get("job") or {}, stages.get(cur) or {}
    name = job.get("label") or ((snap.get("profile") or {}).get("target") or {}).get("file") or job.get("job_id") or "Render"
    build = snap.get("engine_build")
    over = next((k for k in ("S4", "S3", "S2", "S1") if stages[k]["state"] in (DONE, RESTORED)), None)      # between two stages
    pct, col, left = (s or stages.get(over) or {}).get("pct"), STAGE_COLOR.get(cur or over, GRAY), ""
    if not snap.get("active"):
        ok, spent = snap.get("ok"), fmt_short(now - (job.get("started_at") or now))
        broke = next((s for s in stages.values() if s["state"] == FAILED), stages["S3"])
        pct, col = (100, GREEN) if ok else (broke["pct"], ORANGE)
        what = f"{BOLD}{GREEN}Finished{RESET} in {spent}" if ok else f"{BOLD}{ORANGE}Stopped{RESET} after {spent}"
    else:
        what = _PLAIN_TEXT.get(s.get("detail", {}).get("phase") or cur) or "Getting the next step ready"
        if build and now - build["since"] >= 5:
            what = f"Preparing {build['model']} for your graphics card"
            left = f"{fmt_short(now - build['since'])} so far · minutes the first time, then it is remembered"
        elif s.get("paused"):
            left = f"{ORANGE}Paused{RESET} · P goes on"
        elif s.get("eta_s") is not None:
            left = f"{BOLD}{fmt_short(s['eta_s'])} left{RESET}" + (f" · ready at about {fmt_clock(s['eta_at'], now)[:5] + fmt_clock(s['eta_at'], now)[8:]}"
                                                                  if cur == "S3" else " in this step · then the swap")
        elif cur in ("S2", "S3"):
            left = "Finishing this step" if s["total"] and s["done"] >= s["total"] else "Working out the time left"
    text = [f"{BOLD}{name}{RESET}", what, left]
    if small:
        return [truncate_visible(" · ".join([f"{col}{BOLD}{int(pct or 0)}%{RESET}", what] + [left] * bool(left)), width)]
    big = big_text(f"{int(pct or 0)}%")
    return [truncate_visible(f" {col}{b}{RESET}{' ' * (18 - len(b))}{t}", width) for b, t in zip(big, text)]


def queue_cells(queues: Optional[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """[(label, 'depth/cap')] for the three stages; the GPU cell is absent when the path cannot count its workers."""
    if not queues:
        return []
    cells = [("Decode Queue", f"{queues['decode']['depth']}/{queues['decode']['cap']}")]
    if queues.get("gpu"):
        cells.append(("GPU Queue", f"{queues['gpu']['busy']}/{queues['gpu']['cap']}"))
    cells.append(("Encode Queue", f"{queues['encode']['depth']}/{queues['encode']['cap']}"))
    return cells


def render_queue_line(queues: Optional[Dict[str, Any]], *, color: bool) -> str:
    """`Decode Queue: 8/8 | GPU Queue: 4/4 | Encode Queue: 2/8  [GPU-BOUND]`. Empty until the monitor has sampled."""
    cells = queue_cells(queues)
    if not cells:
        return ""
    unit = f" {queues['unit']}" if queues.get("unit") else ""
    body = " | ".join(f"{label}: {value}" for label, value in cells) + unit
    bound = queues.get("bound")
    if queues.get("unit") == "chunks" and not bound:
        return body
    if not bound:
        tag = f"{DIM if color else ''}[bound: measuring]{RESET if color else ''}"
    else:
        text = f"[{bound}]"
        healthy = bound == "GPU-BOUND"            # a GPU-bound render is the shape this pipeline should have
        tag = f"{BOLD if healthy else YELLOW}{text}{RESET}" if color else text
    return f"{body}  {tag}"


def render_telemetry_lines(snap: Dict[str, Any], *, color: bool, width: int = 110, detailed: bool = False) -> List[str]:
    t = snap["telemetry"]
    lat, bn, hr = t["latency_ms"], t["bottleneck"], t["hit_rates"]
    short = width < 120
    parts = []
    for key, label, abbr, _ in LATENCY_COLUMNS:
        text = f"{abbr if short else label} {_num(lat.get(key))}"
        if bn and bn["stage"] == key and color:
            text = f"{RED if bn['severity'] == 'red' else YELLOW}{text}{RESET}"
        parts.append(text)
    line1 = ("⏱ " if color else "ms/frame: ") + " | ".join(parts) + " ms" + (f"  (other {_num(lat.get('other'))})" if lat.get("other") else "")
    if bn:
        tag = f"[BOTTLENECK: {bn['label']} {_num(bn['share_pct'], '{:.0f}')}%]"
        tag = f"{RED if bn['severity'] == 'red' else YELLOW}{BOLD}{tag}{RESET}" if color else tag
    else:
        tag = f"{DIM if color else ''}[bottleneck: measuring]{RESET if color else ''}"
    roi = "off" if hr.get("smart_skip_enabled") is False and hr["smart_skip_roi_reused_pct"] is None else f"{_num(hr['smart_skip_roi_reused_pct'])}%"
    line2 = (f"{tag}  Smart-Skip ROI reused {roi} · Stage-2 face-free skipped {_num(hr['stage2_face_free_skipped_pct'])}% · "
             f"VRAM {_num(hr['vram_allocated_gb'], '{:.2f}')} / peak {_num(hr['vram_peak_gb'], '{:.2f}')} GB")
    lines = [line1, line2]
    queue_line = render_queue_line(t.get("queues"), color=color)
    if queue_line:
        lines.append(queue_line)

    if detailed:
        hist_parts = []
        valid_vals = [v for v in lat.values() if v is not None and v > 0]
        total_lat = sum(valid_vals) if valid_vals else 0.0
        for key, label, abbr, _ in LATENCY_COLUMNS:
            val = lat.get(key)
            if val is not None and total_lat > 0:
                share = (val / total_lat) * 100.0
                bar_len = int(round(share / 10.0))
                bar_str = "█" * bar_len + "░" * max(0, 10 - bar_len)
                hist_parts.append(f"{abbr}:[{bar_str}]{share:.0f}%({val:.1f}ms)")
        if hist_parts:
            hdr = f"{BOLD}{GRAY}Histograms:{RESET} " if color else "Histograms: "
            lines.append(hdr + " ".join(hist_parts[:4]))
            if len(hist_parts) > 4:
                lines.append("            " + " ".join(hist_parts[4:]))

        try:
            import psutil
            cpu_percs = psutil.cpu_percent(percpu=True)
            if cpu_percs:
                cpu_items = [f"C{i}:{int(p)}%" for i, p in enumerate(cpu_percs[:16])]
                hdr_cpu = f"{BOLD}{GRAY}CPU Util:{RESET} " if color else "CPU Util: "
                lines.append(hdr_cpu + " ".join(cpu_items))
        except Exception as exc:
            _swallowed("terminal_dashboard:cpu_util", exc)

    return lines


def render_hotkey_footer(
    *,
    paused: bool = False,
    throttle: bool = False,
    detailed: bool = False,
    color: bool = True,
    width: Optional[int] = None,
    message: Optional[str] = None,
    batch: bool = False,
    batch_expanded: bool = False,
) -> str:
    """The keys that work while a job runs, or `message` for the moment after one was pressed."""
    if message:
        line = f"{GOLD}▶{RESET} {message}"
        return line if color else strip_ansi(line)
    long = [("P", "Go on" if paused else "Pause"), ("D", "Details" + (" ON" if detailed else "")), ("T", "Slow mode" + (" ON" if throttle else "")),
            ("S", "Save a debug picture"), ("Q", "Save and stop")]
    short = [("P", "Go on" if paused else "Pause"), ("D", "Details"), ("T", "Slow"), ("S", "Picture"), ("Q", "Stop")]
    for keys in (long, short):
        if batch:
            keys.insert(4, ("B", "Next jobs only" if batch_expanded else "All jobs"))
        line = "   ".join(f"{GOLD}{k}{RESET} {text}" for k, text in keys)
        if width is None or visible_len(line) <= width:
            break
    return line if color else strip_ansi(line)


def compose_live_lines(snap: Dict[str, Any], *, color: bool, width: int, height: int, detailed: bool = False,
                       footer: Optional[str] = None, batch_rows: int = 8) -> List[str]:
    """The live panel, fitted to the terminal. A short terminal loses, in this order: the rows of the batch table, the empty
    lines, the batch panel, the technical lines, the big digits."""
    box = _Box(width)
    job, upd = snap.get("job") or {}, snap.get("updated_at") or 0
    n, count = job.get("batch_index"), job.get("batch_count")
    title = f"{BOLD}{VIOLET}ROOP ULTIMATE{RESET}" + (f"  {BOLD}JOB {n} of {count}{RESET}" if n and count and int(count) > 1 else "")
    hero, stages = render_hero(snap, box.inner), render_stage_lines(snap, color=True, width=box.inner)
    gauges = render_gauges(snap.get("system"), box.inner) if snap.get("active") else ""
    tech = [rule_line(f"{GRAY}time per frame · queues · system{RESET}", color=True, width=box.inner),
            *render_telemetry_lines(snap, color=True, width=box.inner, detailed=True),
            render_system_line(snap.get("system"), color=True, width=box.inner)] if detailed else []
    tech = [ln for ln in tech if ln]
    fixed = 2 + len(hero) + len(stages) + bool(gauges) + bool(footer)
    if fixed > height:
        hero = render_hero(snap, box.inner, small=True)
        fixed -= 2
    tech = tech[:max(0, height - fixed)]
    room = height - fixed - len(tech)
    batch = snap.get("batch")
    gaps = 3 + bool(gauges) + bool(tech) + bool(batch) + bool(footer)      # one above each part, one below the last
    airy = room >= gaps + (2 if batch else 0)
    room -= gaps if airy else 0
    blines: List[str] = []
    if batch and room >= 2:
        rows = min(batch_rows, room - 4)                 # rule + bar + column header + "… more" line
        blines = render_batch_lines(batch, color=True, width=box.inner, now=upd, **({"max_rows": rows} if rows > 0 else {"compact": True}))
    spent = f"{fmt_short(upd - (job.get('started_at') or upd))}"
    lines = [box.top(title, f"{GRAY}{spent + ' so far · ' if snap.get('active') else ''}{fmt_clock(upd)}{RESET}")]
    for part in (hero, stages, blines, [gauges] if gauges else [], tech, [footer] if footer else []):
        if part:
            lines += [box.row()] * airy + [box.row(ln) for ln in part]
    lines += [box.row()] * airy + [box.bottom()]
    return lines if color else [strip_ansi(ln) for ln in lines]


def render_log_lines(snap: Dict[str, Any], only: Optional[Tuple[str, ...]] = None) -> List[str]:
    """Plain, ANSI-free, one-record-per-line text for pipes, CI and pytest (`key=value`, greppable).

    `only` limits the stage records to those ids (a heartbeat prints the RUNNING stage, not the three that are over)."""
    wall = snap.get("updated_at")
    stamp = fmt_clock(wall)
    lines = []
    for sid in ("S1", "S2", "S3", "S4"):
        s = snap["stages"][sid]
        if s["state"] == PENDING or (only is not None and sid not in only):
            continue
        rec = [f"[Dashboard] t={stamp} stage={sid}({s['name']}) state={s['state']}"]
        if s["state"] != SKIPPED:
            rec.append(f"pct={_num(s['pct'])} done={_count(s['done'])}/{_count(s['total'])} unit={s['unit']}")
            if s["rate"] is not None:
                rec.append(f"rate={_num(s['rate'])}/s")
            rec.append(f"elapsed={fmt_dur(s['elapsed_s'])}")
            if s["state"] == RUNNING:
                rec.append("paused=yes" if s["paused"] else f"eta={fmt_eta(s['eta_s'], s['eta_at'], wall)}")
            extra = _stage_extra(s)
            if extra:
                rec.append("note=" + extra.replace(" · ", "; "))
        lines.append(" ".join(rec))
    t = snap["telemetry"]
    if t["frames"]:
        bn, hr = t["bottleneck"], t["hit_rates"]
        ms = " ".join(f"{k}={_num(v)}" for k, v in t["latency_ms"].items())
        lines.append(f"[Telemetry] t={stamp} ms_per_frame {ms} | bottleneck="
                     + (f"{bn['stage']}:{_num(bn['share_pct'], '{:.0f}')}%" if bn else "n/a")
                     + f" | smart_skip_roi_reused={_num(hr['smart_skip_roi_reused_pct'])}% stage2_face_free_skipped="
                       f"{_num(hr['stage2_face_free_skipped_pct'])}% | vram_gb={_num(hr['vram_allocated_gb'], '{:.2f}')}/peak "
                       f"{_num(hr['vram_peak_gb'], '{:.2f}')}")
        q = t.get("queues")
        if q:
            cells = " ".join(f"{label.split()[0].lower()}_queue={value}" for label, value in queue_cells(q))
            lines.append(f"[Telemetry] t={stamp} queues {cells} bound={q.get('bound') or 'n/a'} basis={q.get('bound_basis')}")
    return lines


# ── module-level facade (what the pipeline calls) ────────────────────────────────────────────────────────────────

manager = TerminalProgressManager()


def _guard(name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except Exception as exc:                              # a dashboard fault must never end a render
        _swallowed(f"roop/terminal_dashboard.py:{name}", exc, "dashboard call skipped")
        return None


def begin_job(job: Optional[Dict[str, Any]] = None, profile: Optional[Dict[str, Any]] = None) -> None:
    _guard("begin_job", manager.begin_job, job, profile)


def end_job(ok: bool = True) -> None:
    _guard("end_job", manager.end_job, ok)


def print_above(lines: List[str]) -> None:
    """An alert (one line: through the filter, so a repeated one stops) or a report (several lines: as it is) above the panel."""
    if len(lines) == 1:
        print(lines[0], flush=True)
    else:
        _guard("print_above", manager._print_plain, list(lines))


def handle_key(key: str) -> Optional[str]:
    return manager.handle_key(key)


def s1_step(name: str) -> None:
    _guard("s1_step", manager.s1_step, name)


def s1_finish() -> None:
    _guard("s1_finish", manager.s1_finish)


def s4_step(name: str, wall_s: Optional[float] = None) -> None:
    _guard("s4_step", manager.s4_step, name, wall_s)


def s4_end(ok: bool = True) -> None:
    _guard("s4_end", manager.s4_end, ok)


def attach_bar(bar: Any) -> None:
    _guard("attach_bar", manager.attach_bar, bar)


def detach_bar(bar: Any) -> None:
    _guard("detach_bar", manager.detach_bar, bar)


def claims_bar(desc: Any) -> bool:
    """True while a job is live and the dashboard paints this pipeline bar itself (ChunkedProgress then stays silent)."""
    return bool(manager.active and str(desc or "").startswith(CLAIMED_BAR_PREFIXES))


def batch_summary_lines(src: Optional[Dict[str, Any]], *, color: bool, width: int,
                        wall: Optional[float] = None) -> List[str]:
    if not src or src.get("busy"):
        return []
    view = build_batch_view(src, manager._history, time.time() if wall is None else wall, None)
    return render_batch_summary(view, color=color, width=width)


def print_batch_summary(src: Optional[Dict[str, Any]]) -> None:
    """Print the finished queue's table (called by the queue runner once its last job is over)."""
    def run() -> None:
        m = mode()
        if m == "off":
            return
        color = m == "live" and _color_on() and _enable_windows_vt()
        width = max(60, shutil.get_terminal_size((120, 30)).columns) - 1
        lines = batch_summary_lines(src, color=color, width=width)
        if not color:
            lines = [ln if ln.startswith("[") else "[Batch] " + ln for ln in lines]
        for ln in lines:
            try:
                print(ln, flush=True)
            except UnicodeEncodeError:
                enc = getattr(sys.stdout, "encoding", None) or "ascii"
                print(ln.encode(enc, "replace").decode(enc, "replace"), flush=True)
    _guard("print_batch_summary", run)


def snapshot() -> Dict[str, Any]:
    return manager.snapshot()


def telemetry_frame() -> Dict[str, Any]:
    """The snapshot as carried by every `/ws/telemetry` frame: no profile (it is constant per job and ~2 KB; REST has it).
    Constant while idle, so the change-only sampler stays quiet."""
    snap = manager.snapshot()
    return {k: v for k, v in snap.items() if k != "profile"}


def reset() -> None:
    """Tests only."""
    manager.end_job(ok=False, _quiet=True)
    manager._snap = _idle_snapshot()
