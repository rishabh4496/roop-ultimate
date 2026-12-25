from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from roop.geometry_3d.base import Camera, HeadFit
from roop.geometry_3d.fitter import fit_head, fit_identity, smooth
from roop.geometry_3d.ict_model import IctModel


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


def _shape() -> np.ndarray:
    points = np.zeros((68, 3), dtype=np.float32)
    jaw_x = np.linspace(-5.0, 5.0, 17)
    points[:17, 0] = jaw_x
    points[:17, 1] = -1.0 - 3.0 * np.sqrt(np.maximum(0.0, 1.0 - (jaw_x / 5.5) ** 2))
    points[:17, 2] = 0.2 + 0.25 * np.abs(jaw_x)
    for start, xs, ys in ((17, np.linspace(-3.7, -0.4, 5), [2.0, 2.4, 2.5, 2.3, 1.9]),
                          (22, np.linspace(0.4, 3.7, 5), [1.9, 2.3, 2.5, 2.4, 2.0])):
        points[start:start + 5, 0] = xs
        points[start:start + 5, 1] = ys
        points[start:start + 5, 2] = 0.6 + 0.1 * np.cos(xs)
    points[27:31] = np.array([[-0.5, 1.5, 0.7], [-0.3, 0.7, 1.0], [-0.1, 0.0, 1.2], [0.1, -0.5, 1.4]])
    points[31:36] = np.array([[-1.2, -0.7, 1.0], [-0.6, -1.0, 1.3], [0.0, -1.1, 1.5], [0.6, -1.0, 1.3], [1.2, -0.7, 1.0]])
    for start, center_x in ((36, -2.0), (42, 2.0)):
        angle = np.linspace(np.pi, -np.pi, 6, endpoint=False)
        points[start:start + 6, 0] = center_x + 0.9 * np.cos(angle)
        points[start:start + 6, 1] = 0.8 + 0.45 * np.sin(angle)
        points[start:start + 6, 2] = 0.95 + 0.05 * np.cos(angle)
    mouth = np.linspace(0.0, 2 * np.pi, 20, endpoint=False)
    points[48:68, 0] = 1.8 * np.cos(mouth)
    points[48:68, 1] = -2.2 + 0.75 * np.sin(mouth)
    points[48:68, 2] = 1.1 + 0.1 * np.cos(mouth)
    return points


def _model(seed: int = 4) -> IctModel:
    rng = np.random.default_rng(seed)
    base = _shape()
    ids = rng.normal(0, 0.035, (100, 68, 3)).astype(np.float16)
    expr = rng.normal(0, 0.025, (53, 68, 3)).astype(np.float16)
    expr[0] *= 0.1
    expr[0, 60:68, 1] -= 0.9
    expr[0, :17, 1] -= 0.25
    return IctModel(base, np.array([[0, 1, 2]], np.int32), np.zeros((3, 2), np.float32),
                    np.array([[0, 1, 2]], np.int32), ids, expr, np.arange(68, dtype=np.int32),
                    np.array(["jawOpen"] + [f"exp{i}" for i in range(52)]), "0" * 64)


def _rotation(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    def axis(angle: float, vector: tuple[int, int, int]) -> np.ndarray:
        r, _ = cv2.Rodrigues(np.asarray(vector, dtype=np.float64) * np.deg2rad(angle))
        return r
    return axis(roll, (0, 0, 1)) @ axis(yaw, (0, 1, 0)) @ axis(pitch, (1, 0, 0)) @ np.diag((1.0, -1.0, -1.0))


def _observe(model: IctModel, alpha: np.ndarray, beta: np.ndarray, yaw: float, pitch: float = 0,
             roll: float = 0, noise: float = 0, seed: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    camera = Camera.of(640, 480)
    R = _rotation(yaw, pitch, roll)
    t = np.array((0.8, -0.4, 65.0))
    pixels = camera.project(model.landmarks(alpha, beta) @ R.T + t)
    if noise:
        pixels += np.random.default_rng(seed).normal(0, noise, pixels.shape)
    return pixels, R, t


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.rad2deg(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def test_fit_head_recovers_pose_and_expression_with_deterministic_outliers():
    model = _model()
    alpha = np.zeros(100, np.float32)
    beta = np.zeros(53, np.float32)
    beta[0] = 0.55
    points, expected_R, _ = _observe(model, alpha, beta, 42, -12, 23, 0.2)
    fit = fit_head(model, alpha, points, (640, 480))
    assert fit is not None
    assert _angle(fit.R, expected_R) < 2.0
    assert fit.error < 0.015
    assert abs(float(fit.beta[0]) - beta[0]) < 0.2

    bad = points.copy()
    bad[[1, 4, 14, 20, 44, 63]] += np.array((38.0, -31.0))
    one = fit_head(model, alpha, bad, (640, 480))
    two = fit_head(model, alpha, bad, (640, 480))
    assert one is not None and two is not None
    assert _angle(one.R, expected_R) < 4.0
    np.testing.assert_array_equal(one.R, two.R)
    np.testing.assert_array_equal(one.beta, two.beta)


def test_fit_head_rejects_nan_and_keeps_mirrored_input_in_front():
    model = _model()
    alpha = np.zeros(100, np.float32)
    points, _, _ = _observe(model, alpha, np.zeros(53, np.float32), 25)
    nan = points.copy()
    nan[0, 0] = np.nan
    assert fit_head(model, alpha, nan, (640, 480)) is None
    mirrored = points.copy()
    mirrored[:, 0] = 640 - mirrored[:, 0]
    fit = fit_head(model, alpha, mirrored, (640, 480))
    assert fit is None or (fit.t[2] > 0 and (fit.R @ np.array((0, 0, 1)))[2] < 0.18)


def test_fit_identity_returns_bounded_joint_estimate():
    model = _model(19)
    alpha = np.linspace(-0.8, 0.8, 100, dtype=np.float32)
    beta = np.zeros(53, np.float32)
    views = [_observe(model, alpha, beta, yaw, 5, -8, 0.15, abs(yaw) + 50)[0] for yaw in (-45, 0, 50)]
    got = fit_identity(model, [(points, (640, 480)) for points in views])
    assert got.shape == (100,) and got.dtype == np.float32
    assert np.isfinite(got).all() and np.max(np.abs(got)) <= 3.0


def _fit(R: np.ndarray, t: np.ndarray | None = None, beta: np.ndarray | None = None) -> HeadFit:
    return HeadFit(R, np.array((0.0, 0.0, 65.0)) if t is None else t, np.zeros(100, np.float32),
                   np.zeros(53, np.float32) if beta is None else beta, Camera.of(640, 480), 0.0)


def test_smooth_is_zero_lag_fills_short_gaps_and_splits_long_gaps():
    same = _fit(_rotation(10))
    unchanged = smooth({i: same for i in range(8)})
    assert all(np.array_equal(item.R, same.R) and np.array_equal(item.t, same.t) for item in unchanged.values())

    steady = {i: _fit(_rotation(i * 2), np.array((float(i), 0.0, 65.0))) for i in range(8)}
    smoothed = smooth(steady)
    assert set(smoothed) == set(steady)
    for i in range(8):
        assert _angle(smoothed[i].R, steady[i].R) < 1e-6
        np.testing.assert_allclose(smoothed[i].t, steady[i].t, atol=1e-12)

    sparse = smooth({0: _fit(_rotation(0)), 6: _fit(_rotation(30)), 14: _fit(_rotation(90))})
    assert set(sparse) == set(range(0, 7)) | {14}
    assert _angle(sparse[3].R, _rotation(15)) < 1e-6


def test_model_load_rejects_bad_archive(tmp_path: Path):
    path = tmp_path / "bad.npz"
    np.savez(path, v_mean=np.zeros((1, 3), np.float32))
    with pytest.raises(ValueError, match="archive keys mismatch"):
        IctModel.load(path)


_REAL_MODEL = Path(__file__).resolve().parents[1] / "models" / "ict_facekit_shell_v1.npz"


@pytest.mark.skipif(not _REAL_MODEL.is_file(), reason="optional ICT mesh archive is absent")
def test_real_mesh_extreme_yaw_pose_and_jaw_open():
    model = IctModel.load(_REAL_MODEL)
    rng = np.random.default_rng(20261225)
    alpha = rng.normal(0, 0.22, 100).astype(np.float32)
    beta = rng.uniform(0.08, 0.2, 53).astype(np.float32)
    jaw = next(i for i, name in enumerate(model.expression_names) if str(name).lower() == "jawopen")
    beta[jaw] = 0.58
    rows = []
    for yaw in (-85, -60, 0, 60, 85):
        pitch, roll = float(rng.uniform(-25, 25)), float(rng.uniform(-35, 35))
        points, expected_R, _ = _observe(model, alpha, beta, yaw, pitch, roll, 1.0, 1000 + yaw)
        fit = fit_head(model, alpha, points, (640, 480))
        assert fit is not None, f"fit failed at yaw {yaw}"
        angle = _angle(fit.R, expected_R)
        rows.append((yaw, angle, fit.error, float(fit.beta[jaw])))
        assert angle < 2.0, f"yaw {yaw}: {angle:.3f} degrees"
        assert fit.error < 0.02, f"yaw {yaw}: reprojection error {fit.error:.4f}"
        assert abs(float(fit.beta[jaw]) - float(beta[jaw])) < 0.25, f"yaw {yaw}: jawOpen not recovered"
    print("yaw | pose deg | reprojection | jawOpen")
    for row in rows:
        print(f"{row[0]:>4} | {row[1]:>8.3f} | {row[2]:>12.5f} | {row[3]:.3f}")


def test_an_ordinary_face_measured_a_little_wrong_gets_no_expression():
    """68 points say little about the cheeks: once a pixel of noise was explained by puffing them up."""
    model, still = _model(7), np.zeros(53, np.float32)
    strong = []
    for seed in range(6):
        points, _, _ = _observe(model, np.zeros(100, np.float32), still, 20, noise=0.8, seed=seed)
        strong.append(np.sort(fit_head(model, np.zeros(100, np.float32), points, (640, 480)).beta)[-5:].mean())
    assert max(strong) < 0.3, strong
