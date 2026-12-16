"""Guarded alignment and association tests for the face-engine pipeline."""
from __future__ import annotations


import numpy as np
import pytest

torch = pytest.importorskip("torch")

from face_engine.pipeline.aligner import (
    ProfileGuardedAligner,
    estimate_similarity_transform_cuda,
    profile_guarded_similarity_cuda,
    template_tensor,
)
from face_engine.pipeline.detector import GPUDetections
from face_engine.pipeline.tracker import (
    ByteTrackConfig,
    RobustByteTracker,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
CUDA0 = torch.device("cuda", 0)


# ---------------------------------------------------------------------------- geometry


# ---------------------------------------------------------------------------- aligner
def _frontal_kps(n: int = 1, size: float = 120.0) -> torch.Tensor:
    """ArcFace-like frontal landmarks, ~``size`` px face, rolled 0."""
    tpl = torch.tensor([[38.29, 51.70], [73.53, 51.50], [56.03, 71.74],
                        [41.55, 92.37], [70.73, 92.20]], dtype=torch.float64)
    return ((tpl - 56.0) * (size / 112.0) + torch.tensor([640.0, 360.0], dtype=torch.float64)
            ).expand(n, 5, 2).clone()


def _compress(kps: torch.Tensor, k: float) -> torch.Tensor:
    """Simulated yaw: squeeze x about the nose by ``k = cos(yaw)``."""
    out = kps.clone()
    nose_x = kps[:, 2:3, 0]
    out[..., 0] = nose_x + (kps[..., 0] - nose_x) * k
    return out


def test_guarded_similarity_equals_umeyama_when_the_guard_does_not_fire() -> None:
    rng = np.random.default_rng(3)
    kps = _frontal_kps(8) + torch.as_tensor(rng.normal(0, 2, (8, 5, 2)))
    theta = torch.as_tensor(rng.uniform(-np.pi, np.pi, 8))
    c, s = torch.cos(theta), torch.sin(theta)
    rot = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    kps = (kps - 640.0) @ rot.transpose(1, 2) + 640.0      # any roll, incl. upside down
    dst = template_tensor(256, device="cpu", dtype=torch.float64)
    guarded, ratio, clamped = profile_guarded_similarity_cuda(kps, dst, 0.15)
    plain = estimate_similarity_transform_cuda(kps, dst).float()
    assert not bool(clamped.any()) and float(ratio.min()) > 0.5
    assert torch.allclose(guarded, plain, atol=1e-4)
    no_guard, _, _ = profile_guarded_similarity_cuda(kps, dst, 0.0)
    assert torch.allclose(no_guard, plain, atol=1e-4)


def test_profile_guard_fires_only_at_steep_yaw_and_holds_the_crop_scale() -> None:
    dst = template_tensor(256, device="cpu", dtype=torch.float64)
    base = _frontal_kps()
    yaws = np.arange(0, 90, 1.0)
    rows = []
    for yaw in yaws:
        kps = _compress(base, float(np.cos(np.deg2rad(yaw))))
        g, ratio, clamped = profile_guarded_similarity_cuda(kps, dst, 0.15)
        u, _, _ = profile_guarded_similarity_cuda(kps, dst, 0.0)
        scale = lambda m: float(torch.linalg.det(m[0, :, :2].double()).sqrt())
        rows.append((yaw, float(ratio[0]), bool(clamped[0]), scale(g), scale(u)))
    ratio = np.array([r[1] for r in rows])
    fired = np.array([r[2] for r in rows])
    guarded = np.array([r[3] for r in rows])
    plain = np.array([r[4] for r in rows])
    first = int(np.argmax(fired))
    # The guard is a steep-profile guard: it does not fire before ~75 deg.
    assert fired.any() and yaws[first] >= 75, (yaws[first], ratio[:: 10])
    assert np.array_equal(fired, ratio < 0.15)
    assert np.array_equal(guarded[~fired], plain[~fired])
    # Past the threshold the unguarded zoom swings back toward frontal; the
    # guarded one does not fall below its value at the threshold.
    assert plain[-1] < plain[first] - 1e-3
    assert guarded[first:].min() >= guarded[first] - 1e-9
    # And it is continuous at the threshold (no zoom jump when it engages).
    assert abs(guarded[first] - guarded[first - 1]) < 0.02 * guarded[first - 1]


def test_fully_collapsed_profile_stays_a_usable_matrix() -> None:
    dst = template_tensor(256, device="cpu", dtype=torch.float64)
    kps = _compress(_frontal_kps(), 0.0)          # every point on one vertical line
    m, _, clamped = profile_guarded_similarity_cuda(kps, dst, 0.15)
    assert bool(clamped[0]) and bool(torch.isfinite(m).all())
    det = float(torch.linalg.det(m[0, :, :2]))
    assert det > 0


@cuda
@pytest.mark.gpu
def test_aligner_crops_on_cuda_through_kornia() -> None:
    frame = torch.rand(1, 3, 720, 1280, device=CUDA0) * 255
    kps = torch.cat([_frontal_kps(), _compress(_frontal_kps(), 0.05)]).to(CUDA0).float()
    out = ProfileGuardedAligner().align(frame, kps)
    assert out.crops.shape == (2, 3, 256, 256) and out.crops.device == CUDA0
    assert out.clamped.tolist() == [False, True] and bool(out.valid.all())
    assert bool(torch.isfinite(out.crops).all())
    # The frontal face lands on the ArcFace-256 template.
    m = out.matrices[0]
    mapped = kps[0] @ m[:, :2].T + m[:, 2]
    assert float((mapped - template_tensor(256, device=CUDA0)).norm(dim=-1).max()) < 1.5


# ---------------------------------------------------------------------------- tracker
def _detections(boxes: list[list[float]], scores: list[float]) -> GPUDetections:
    b = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    rel = torch.tensor([[.3, .4], [.7, .4], [.5, .55], [.35, .75], [.65, .75]])
    k = b[:, None, :2] + rel[None] * (b[:, None, 2:] - b[:, None, :2])
    s = torch.tensor(scores, dtype=torch.float32)
    idx = torch.zeros(len(scores), dtype=torch.int64)
    return GPUDetections(b, k, s, idx, (1080, 1920), 1)


def _profile_turn(tracker: RobustByteTracker) -> list[list[int]]:
    """A face drifting right 4 px/frame while turning to profile: score
    0.90 -> 0.22 for frames 3-8 (the box narrows as the head turns), back up."""
    scores = [0.90, 0.85, 0.60, 0.35, 0.28, 0.22, 0.22, 0.24, 0.31, 0.72]
    ids = []
    for i, sc in enumerate(scores):
        x = 800 + 4 * i
        narrow = 12 if 3 <= i <= 8 else 0
        out = tracker.update(_detections([[x + narrow, 300, x + 200 - narrow, 560]], [sc]))
        ids.append(out.track_ids)
    return ids


def test_bytetrack_keeps_the_id_through_a_profile_turn_at_score_022() -> None:
    t = RobustByteTracker()
    ids = _profile_turn(t)
    assert ids == [[0]] * 10
    assert t.stats.low_matches == 6 and t.stats.new_tracks == 1 and t.stats.lost_events == 0


def test_without_the_second_association_the_same_turn_loses_the_face() -> None:
    """Control arm (mutation proof): single-threshold tracking on the same input."""
    t = RobustByteTracker(ByteTrackConfig(low_association=False, emit_lost=False))
    ids = _profile_turn(t)
    assert ids[:3] == [[0]] * 3
    assert all(i == [] for i in ids[3:9])         # six frames with no face
    assert ids[9] == [1]                          # and a NEW identity afterwards


def test_low_detections_never_start_tracks() -> None:
    t = RobustByteTracker()
    for _ in range(5):
        out = t.update(_detections([[100, 100, 200, 200]], [0.45]))
        assert out.track_ids == []
    assert t.stats.new_tracks == 0


def test_lost_track_is_predicted_on_its_velocity_then_dropped_after_5_frames() -> None:
    t = RobustByteTracker()
    for i in range(12):                           # learn a +10 px/frame motion
        t.update(_detections([[100 + 10 * i, 100, 200 + 10 * i, 200]], [0.9]))
    last_x = 100 + 10 * 11
    xs = []
    for j in range(5):
        out = t.update(_detections([], []))
        assert out.track_ids == [0] and out.predicted == [True]
        xs.append(float(out.detections.boxes[0, 0]))
    steps = np.diff([last_x] + xs)
    assert np.all(steps > 7) and np.all(steps < 13), steps     # still moving ~10 px/frame
    kps0 = out.detections.kps[0, 0]
    assert abs(float(kps0[0]) - (xs[-1] + 0.3 * 100)) < 3      # landmarks moved with it
    assert t.update(_detections([], [])).track_ids == []            # 6th miss: dropped
    assert t.stats.removed == 1


def test_motion_compensated_ema_does_not_trail_a_moving_face() -> None:
    def lag(compensated: bool) -> float:
        t = RobustByteTracker(ByteTrackConfig(motion_compensated_ema=compensated))
        err = []
        for i in range(30):
            x = 100 + 20 * i                       # fast: 20 px/frame
            out = t.update(_detections([[x, 100, x + 100, 200]], [0.9]))
            err.append(abs(float(out.detections.kps[0, 0, 0]) - (x + 30)))
        return float(np.mean(err[10:]))
    plain, compensated = lag(False), lag(True)
    assert plain > 5.0                             # 20 * (1 - 0.75) / 0.75 = 6.7 px behind
    assert compensated < 1.0


def test_on_lost_notifies_the_callback() -> None:
    calls = []
    t = RobustByteTracker(on_lost=lambda: calls.append(1))
    t.update(_detections([[100, 100, 200, 200]], [0.9]))
    t.update(_detections([], []))
    assert calls == [1]
