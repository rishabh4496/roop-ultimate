"""NeuFlow v2 back end (`roop/flow_backend.py`): loading and fallback, large-displacement accuracy, aspect ratio,
the forward-backward occluder mask, numerics, close(), grey input and latency.

Ground truth is a known translation of seeded multi-scale colour noise, so every assertion is in pixels.
Flow convention: content that moves by +d gives flow +d at its pixels (curr(p + flow) ~ prev(p)).
The latency test is marked `perf` and is not part of the default run.
"""
import gc
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

APP = Path(__file__).resolve().parents[1]
for _p in (str(APP), str(APP / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roop import flow_backend as fb  # noqa: E402
from roop import model_integrity as mi  # noqa: E402
from roop import tracking_models as tm  # noqa: E402

RECORD = next(m for m in json.loads((APP / "model_manifest.json").read_text(encoding="utf-8"))["models"]
              if m["file"] == tm.NEUFLOW)
GPU = ["CUDAExecutionProvider"]
H, W, MARGIN = 480, 640, 100


def _local_weights():
    """The owner's local copy, admitted only if its bytes match the manifest. Skipped when the file is not here."""
    path = APP / "models" / tm.NEUFLOW
    if not path.is_file():
        pytest.skip("neuflow_mixed.onnx is not on this machine")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == RECORD["sha256"], "models/neuflow_mixed.onnx != manifest"
    return str(path)


def _gpu_or_skip():
    import onnxruntime as ort
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("no CUDAExecutionProvider in onnxruntime")


def _texture(h, w, seed):
    """Seeded multi-scale colour noise: a mid-frequency texture that flow can lock to."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    for sigma, weight in ((1.0, 1.0), (2.5, 1.0), (6.0, 1.5)):
        img += weight * cv2.GaussianBlur(rng.standard_normal((h, w, 3)).astype(np.float32), (0, 0), sigma)
    img -= img.min()
    return (img * (255.0 / max(float(img.max()), 1e-6))).astype(np.uint8)


def _pair(canvas, h, w, d):
    """prev and curr cut from one canvas: content in curr is content of prev moved by d, so flow = +d."""
    dx, dy = d
    prev = canvas[MARGIN:MARGIN + h, MARGIN:MARGIN + w]
    curr = canvas[MARGIN - dy:MARGIN - dy + h, MARGIN - dx:MARGIN - dx + w]
    return np.ascontiguousarray(prev), np.ascontiguousarray(curr)


def _interior(flow, m=40):
    return flow[m:-m, m:-m]


def _median_epe(flow, d):
    return float(np.median(np.linalg.norm(_interior(flow) - np.float32(d), axis=-1)))


@pytest.fixture(scope="module")
def nf():
    _gpu_or_skip()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fb, "_neuflow_weights", _local_weights)
        net = fb.NeuFlowV2Backend(providers=GPU)
        yield net
        net.close()


# ── 1. loading and fallback (no GPU needed) ──────────────────────────────────────────────────────────
def test_closed_gate_auto_and_explicit_neuflow_fall_back(monkeypatch):
    def closed():
        raise mi.DownloadError("rights gate closed")
    monkeypatch.setattr(fb, "_neuflow_weights", closed)
    lines = []
    auto = fb.select("auto", log=lines.append)
    assert not isinstance(auto, fb.NeuFlowV2Backend)
    assert isinstance(auto, (fb.CvLK, fb.NvofPointTracker))
    lines.clear()
    tracker = fb.select("neuflow_v2", log=lines.append)
    assert isinstance(tracker, fb.CvLK)
    assert any("neuflow" in line.lower() for line in lines), lines


def test_session_build_failure_falls_back_and_frees_its_reservation(monkeypatch):
    import roop.globals
    from roop import strict_session, vram_governor

    def boom(*_a, **_k):
        raise RuntimeError("session build failed")
    monkeypatch.setattr(roop.globals, "execution_providers", GPU)
    monkeypatch.setattr(vram_governor, "query_vram_mb", lambda *_: (9000.0, 3000.0, 12000.0))
    monkeypatch.setattr(fb, "_neuflow_weights", _local_weights)
    monkeypatch.setattr(strict_session, "create_strictly_accelerated_session", boom)
    lines = []
    assert isinstance(fb.select("neuflow_v2", log=lines.append), fb.CvLK)
    assert "session build failed" in lines[0] and not vram_governor._transient


@pytest.mark.parametrize("providers, reading, reason", [
    (["CPUExecutionProvider"], (9000.0, 3000.0, 12000.0), "no GPU provider"),
    (GPU, (300.0, 11700.0, 12000.0), "not enough free video memory")])
def test_no_gpu_or_no_memory_means_lucas_kanade(monkeypatch, providers, reading, reason):
    import roop.globals
    from roop import vram_governor
    monkeypatch.setattr(roop.globals, "execution_providers", providers)
    monkeypatch.setattr(vram_governor, "query_vram_mb", lambda *_: reading)
    monkeypatch.setattr(fb, "_neuflow_weights", _local_weights)
    lines = []
    assert isinstance(fb.select("neuflow_v2", log=lines.append), fb.CvLK) and reason in lines[0]


@pytest.mark.gpu
def test_auto_picks_neuflow_and_the_stage_end_frees_it(monkeypatch):
    _gpu_or_skip()
    import roop.globals
    from roop import model_lifecycle, vram_governor
    monkeypatch.setattr(roop.globals, "execution_providers", GPU)
    monkeypatch.setattr(fb, "_neuflow_weights", _local_weights)
    tracker = fb.select("auto")
    try:
        assert tracker.name == "neuflow_v2" and "neuflow_v2" in vram_governor._transient
    finally:
        assert "neuflow_v2" in model_lifecycle.end_stage("stage2")
    assert not vram_governor._transient and model_lifecycle.end_stage("stage2") == []
    with pytest.raises(RuntimeError):
        tracker.infer(np.zeros((64, 64), np.uint8), np.zeros((64, 64), np.uint8))


def test_wrong_bytes_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(mi, "DEFAULT_MODELS_DIR", str(tmp_path))
    (tmp_path / tm.NEUFLOW).write_bytes(b"not a model")
    with pytest.raises(mi.DownloadError):
        fb._neuflow_weights()


# ── 2. size and provider ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_size_is_what_the_session_reports(nf):
    assert nf.name == "neuflow_v2"
    assert nf.size == (512, 384)
    assert nf.provider == "CUDAExecutionProvider"


@pytest.mark.gpu
def test_the_size_comes_from_the_file_not_the_request(monkeypatch):
    _gpu_or_skip()
    from roop import neuflow_graph
    monkeypatch.setattr(fb, "_neuflow_weights", _local_weights)
    monkeypatch.setattr(neuflow_graph, "ensure", lambda path, *_: path)      # hands back the 768x432 original
    net = fb.NeuFlowV2Backend(size=(512, 384), providers=GPU)
    try:
        assert net.size == (768, 432)
        prev, curr = _pair(_texture(H + 2 * MARGIN, W + 2 * MARGIN, seed=7), H, W, (45, 0))
        assert _median_epe(net.compute_flow(prev, curr), (45, 0)) <= 1.5
    finally:
        net.close()


# ── 3. large displacement ────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
@pytest.mark.parametrize("size", [(640, 480), (1280, 720)])
@pytest.mark.parametrize("d", [(45, 0), (-45, 20), (80, 10)])
def test_large_shift_is_recovered(nf, size, d):
    w, h = size
    prev, curr = _pair(_texture(h + 2 * MARGIN, w + 2 * MARGIN, seed=7), h, w, d)
    flow = nf.compute_flow(prev, curr)
    assert flow.shape == (h, w, 2) and flow.dtype == np.float32
    assert _median_epe(flow, d) <= 1.5


# ── 4. aspect ratio and per-axis scaling ─────────────────────────────────────────────────────────────
@pytest.mark.gpu
@pytest.mark.parametrize("size", [(1000, 400), (400, 700)])
@pytest.mark.parametrize("d", [(30, 0), (0, 25)])
def test_non_4_3_frames_keep_each_axis(nf, size, d):
    w, h = size
    prev, curr = _pair(_texture(h + 2 * MARGIN, w + 2 * MARGIN, seed=8), h, w, d)
    flow = nf.compute_flow(prev, curr)
    assert flow.shape == (h, w, 2)
    med = np.median(_interior(flow).reshape(-1, 2), axis=0)
    assert np.abs(med - np.float32(d)).max() <= 1.5, med


# ── 5. forward-backward occluder ─────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_moving_occluder_is_flagged_and_face_is_kept(nf):
    face_prev, face_curr = _pair(_texture(H + 2 * MARGIN, W + 2 * MARGIN, seed=11), H, W, (6, 2))
    occ = _texture(H, W + 64, seed=12)       # the occluder's own texture; it moves by -40 px in x
    r1 = (150, 340, 300, 420)                # rows y0:y1, cols x0:x1 in frame 1
    r2 = (150, 340, 260, 380)                # the same rectangle in frame 2
    prev = face_prev.copy()
    prev[r1[0]:r1[1], r1[2]:r1[3]] = occ[r1[0]:r1[1], r1[2]:r1[3]]
    curr = face_curr.copy()
    curr[r2[0]:r2[1], r2[2]:r2[3]] = occ[r2[0]:r2[1], r2[2] + 40:r2[3] + 40]

    rect1 = np.zeros((H, W), bool)
    rect1[r1[0]:r1[1], r1[2]:r1[3]] = True
    rect2 = np.zeros((H, W), bool)
    rect2[r2[0]:r2[1], r2[2]:r2[3]] = True
    # prev pixels p whose face point p + (6, 2) is under the rectangle in frame 2, and that were visible in frame 1
    covered_curr = np.zeros((H, W), bool)
    covered_curr[:H - 2, :W - 6] = rect2[2:, 6:]
    newly = covered_curr & ~rect1
    near = cv2.dilate((rect1 | rect2).astype(np.uint8), np.ones((49, 49), np.uint8)) > 0
    far = ~near
    far[:24, :] = far[-24:, :] = False
    far[:, :24] = far[:, -24:] = False
    assert newly.sum() > 1000 and far.sum() > 1000

    fwd, bwd, mask = nf.compute_bidirectional_flow(prev, curr)
    assert fwd.shape == (H, W, 2) and bwd.shape == (H, W, 2) and mask.shape == (H, W) and mask.dtype == bool
    assert (~mask[newly]).mean() >= 0.8
    assert mask[far].mean() >= 0.9

    ys, xs = np.nonzero(newly)
    pick = np.random.default_rng(0).choice(len(ys), size=min(60, len(ys)), replace=False)
    pts = np.stack([xs[pick], ys[pick]], 1).astype(np.float32).reshape(-1, 1, 2)
    _, status, _ = nf.track_checked(prev, curr, pts)
    assert (status.reshape(-1) == 0).mean() >= 0.8


# ── the coaster: a face box carried through frames without a detection ────────────────────────────────
def _coast(tracker, step, occluder=False, frames=8):
    """Anchor a 140x165 face, move it `step` px a frame; (frames followed, worst box-centre error in px)."""
    from roop.flow_coast import FlowCoaster
    ground, face = _texture(540, 960, 5) // 2, _texture(200, 200, 6)
    hand = np.full((140, 90, 3), (120, 160, 205), np.uint8)
    hand[::14] = (60, 90, 130)
    ang = np.linspace(0, 2 * np.pi, 68, endpoint=False)
    mark = np.stack([100 + 55 * np.cos(ang), 105 + 70 * np.sin(ang)], 1)

    def frame(i):
        f, x = ground.copy(), 60 + step * i
        f[150:350, x:x + 200] = face
        if occluder and i:                                  # comes in from the right, against the face's motion
            left = x + 190 - 12 * i
            f[210:350, left:left + 90] = hand
        return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    c = FlowCoaster(tracker=tracker)
    assert c.anchor(frame(0), np.float32([90, 170, 230, 335]), np.float32(mark + (60, 150)))
    worst = 0.0
    for i in range(1, frames + 1):
        r = c.step(frame(i))
        if not r.consistent:
            return i - 1, worst
        worst = max(worst, float(np.hypot(r.bbox[[0, 2]].mean() - (160 + step * i), r.bbox[[1, 3]].mean() - 252.5)))
    return frames, worst


def test_a_gpu_failure_drops_the_face_and_not_the_scan():
    class Broken:
        size = (512, 384)

        def track_checked(self, *_):
            raise RuntimeError("CUDA out of memory")
    assert _coast(Broken(), 5) == (0, 0.0)


@pytest.mark.gpu
@pytest.mark.parametrize("step", [5, 45, 75])
def test_a_whip_pan_is_followed_to_the_end(nf, step):
    followed, worst = _coast(nf, step)
    assert followed == 8 and worst <= 3.0, (followed, worst)


@pytest.mark.gpu
def test_a_whip_pan_is_what_lucas_kanade_loses(nf):
    assert _coast(fb.CvLK(), 75)[0] < 8


@pytest.mark.gpu
def test_an_occluder_does_not_drag_the_coasted_box(nf):
    followed, worst = _coast(nf, 20, occluder=True)
    assert followed >= 6 and worst <= 4.0, (followed, worst)


# ── 6. numerics ──────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_degenerate_pairs_stay_finite(nf):
    tex = _texture(H, W, seed=3)
    black = np.zeros((H, W, 3), np.uint8)
    white = np.full((H, W, 3), 255, np.uint8)
    for a, b in ((black, black), (white, white), (tex, tex), (black, white), (white, black)):
        flow = nf.compute_flow(a, b)
        assert np.isfinite(flow).all()
        fwd, bwd, mask = nf.compute_bidirectional_flow(a, b)
        assert np.isfinite(fwd).all() and np.isfinite(bwd).all() and mask.dtype == bool


@pytest.mark.gpu
def test_identical_pair_has_no_motion(nf):
    tex = _texture(H, W, seed=3)
    flow = nf.compute_flow(tex, tex.copy())
    assert float(np.median(np.linalg.norm(flow, axis=-1))) < 0.5


# ── 7. close() ───────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_close_is_idempotent_and_does_not_leak_device_memory(monkeypatch):
    _gpu_or_skip()
    pynvml = pytest.importorskip("pynvml")
    monkeypatch.setattr(fb, "_neuflow_weights", _local_weights)
    frame = _texture(H, W, seed=1)
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        used = []
        for _ in range(3):
            net = fb.NeuFlowV2Backend(providers=GPU)
            net.compute_flow(frame, frame)
            net.close()
            net.close()
            with pytest.raises(RuntimeError):
                net.compute_flow(frame, frame)
            gc.collect()
            used.append(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
    finally:
        pynvml.nvmlShutdown()
    assert used[-1] - used[0] <= 150 * 2 ** 20, [u / 2 ** 20 for u in used]


# ── 8. grey input ────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_grey_input_gives_the_colour_flow(nf):
    prev, curr = _pair(_texture(H + 2 * MARGIN, W + 2 * MARGIN, seed=7), H, W, (45, 0))
    grey_prev = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    grey_curr = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
    flow_grey = nf.compute_flow(grey_prev, grey_curr)
    flow_colour = nf.compute_flow(prev, curr)
    assert flow_grey.shape == (H, W, 2)
    assert _median_epe(flow_grey, (45, 0)) <= 1.5
    assert float(np.median(np.linalg.norm(_interior(flow_grey) - _interior(flow_colour), axis=-1))) <= 1.0


# ── 9. latency (perf; run only on request) ───────────────────────────────────────────────────────────
def _gpu_name():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.splitlines()[0] if out else ""


@pytest.mark.perf
@pytest.mark.gpu
def test_latency_and_memory_over_100_pairs():
    pynvml = pytest.importorskip("pynvml")
    import roop.globals
    import settings
    from roop.core import decode_execution_providers
    settings._enable_tensorrt_runtime()
    name = _gpu_name()
    limit = 3.0 if "4070" in name else 5.0 if "3060" in name else None
    if limit is None:
        pytest.skip("latency targets are set for RTX 4070 (3.0 ms) and RTX 3060 (5.0 ms), not %r" % name)
    prev, curr = _pair(_texture(384 + 2 * MARGIN, 512 + 2 * MARGIN, seed=7), 384, 512, (45, 0))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fb, "_neuflow_weights", _local_weights)
        mp.setattr(roop.globals, "execution_providers", decode_execution_providers(["tensorrt"]))   # the app's options
        pynvml.nvmlInit()
        used = lambda: pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).used / 2 ** 20  # noqa: E731
        runtime = fb.NeuFlowV2Backend()          # stands in for the detector: Stage 2 has the GPU runtime loaded already
        runtime.infer(prev, curr)
        before = used()
        net = fb.NeuFlowV2Backend()
        try:
            for _ in range(20):
                net.track_checked(prev, curr, np.float32([[250, 190]]))
            added = used() - before
            times = []
            for _ in range(100):
                t0 = time.perf_counter()
                net.infer(prev, curr)
                times.append((time.perf_counter() - t0) * 1000.0)
        finally:
            net.close()
            runtime.close()
    mean, p95 = float(np.mean(times)), float(np.percentile(times, 95))
    print("\nNeuFlow v2 %s: mean %.2f ms, p95 %.2f ms over 100 pairs (limit %.1f ms), %.0f MB on %s"
          % (name, mean, p95, limit, added, net.provider))
    assert mean <= limit
    assert added <= fb.NEUFLOW_VRAM_MB


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
