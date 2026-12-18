"""One immutable 3-D description of a tracked face for one frame, and the math it is built from.

`FaceGeometry` is what the swap reads for a face: its head rotation as an SO(3) matrix and a unit quaternion, a
weak-perspective scale and translation, the 5 alignment keypoints in upright order, the 68 3DMM landmarks with a
per-landmark visibility, and two crop-space maps (the projected mesh silhouette and the self-occlusion map) under the
crop affine the swap uses. Yaw / pitch / roll are derived from the rotation for telemetry and for the smooth ramps
below; nothing averages or interpolates Euler angles (`slerp` interpolates rotations).

PRECISION. Rotation, quaternion, affine and projection math runs in float64 and is stored as float32 (the crop affines
stay float64, which is what `face_util.estimate_norm` returns and every cv2 warp of them already reads). The 3DMM
network is the only FP16 part (tddfa3d_trt.py).

NO STEPS. Every pose-dependent behaviour is a C1 `smoothstep` ramp of |yaw|. At |yaw| <= ALIGN_YAW0 the alignment is
`estimate_norm` exactly (bit-identical crops), and at |yaw| <= SIL_YAW0 the silhouette clamp multiplies the matte by 1.

FRAMES. View space: x right, y down (image), z away from the camera; weak perspective, so a frame point is
`s * R @ X + t` (x, y in frame pixels). Head space: the BFM mean face with x toward the image right of a frontal face,
y down, z into the head (BFM's own frame is diag(1, -1, -1) of this). A frontal, upright face has R = I. Signs:
+yaw = nose toward the viewer's right, +pitch = tilted down, +roll = clockwise on screen (trajectory_cache's
POSE_CONVENTION).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

# Alignment: the 3D-consistent anchor template fades in over this |yaw| band (degrees).
ALIGN_YAW0, ALIGN_YAW1 = 30.0, 60.0
# Silhouette clamp: the matte is held inside the projected mesh over this |yaw| band (degrees).
SIL_YAW0, SIL_YAW1 = 20.0, 45.0
# A surface point counts as visible from this cosine between its normal and the view ray (0 = grazing).
FACING_EDGE = 0.35
# Rasterization grid (cells per crop side) for the silhouette and the self-occlusion map.
RASTER_GRID = 96
# Pose gates of the eye / mouth restores (|yaw|, |pitch| degrees; region facing cosine) and of the far-eye enhancer
# damping (facing cosine). shortcut: bands set from the mesh's geometry, not from footage; calibrate on a real yaw sweep
# (Love.mp4 / angle.mp4) before tightening. Frontal faces sit on the flat ends: gate 1, damping 0, bit-identical.
RESTORE_YAW, RESTORE_PITCH, RESTORE_FACING = (20.0, 50.0), (20.0, 40.0), (0.25, 0.6)
DAMP_FACING = (0.3, 0.7)
# 68-landmark rows (iBUG order, the mesh's keypoints) of the image-left eye, the image-right eye and the mouth.
EYE_L, EYE_R, MOUTH = range(36, 42), range(42, 48), range(48, 68)

# Packed per-face 3DMM state carried on a Face as `face['_geom']` (float32): survives the Stage 2 cache (a plain
# ndarray) and the gap-fill copies (`type(a)(a)` keeps it). See pack / unpack.
_Q, _S, _T, _SHP, _EXP, _KPS = slice(0, 4), 4, slice(5, 8), slice(8, 48), slice(48, 58), slice(58, 68)
PACKED_LEN = 68
N_SHP, N_EXP = 40, 10


# ── scalar ramps ──────────────────────────────────────────────────────────────────────────────────────────────────────
def smoothstep(edge0: float, edge1: float, x):
    """The C1 Hermite ramp 0 -> 1 over [edge0, edge1] (scalar or array)."""
    t = np.clip((np.asarray(x, np.float64) - edge0) / float(edge1 - edge0), 0.0, 1.0)
    r = t * t * (3.0 - 2.0 * t)
    return float(r) if np.ndim(r) == 0 else r


def restore_gate(yaw: float, pitch: float, facing: float) -> float:
    """Strength 0..1 of a plate restore (eyes / mouth) at this pose: a product of C1 ramps, so C1 itself, and
    non-increasing in |yaw| and |pitch| while the region's facing falls. 1 on a frontal face."""
    return ((1.0 - smoothstep(*RESTORE_YAW, abs(yaw))) * (1.0 - smoothstep(*RESTORE_PITCH, abs(pitch)))
            * smoothstep(*RESTORE_FACING, facing))


# ── SO(3) ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def project_so3(m) -> np.ndarray:
    """The rotation nearest `m` (Frobenius), via SVD; never a reflection."""
    u, _s, vt = np.linalg.svd(np.asarray(m, np.float64))
    d = np.sign(np.linalg.det(u @ vt)) or 1.0
    return u @ np.diag([1.0, 1.0, d]) @ vt


def rot_z(deg: float) -> np.ndarray:
    """In-plane rotation, clockwise on screen for +deg (y down)."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_from_matrix(r) -> np.ndarray:
    """Unit quaternion (x, y, z, w), w >= 0, of a rotation matrix (Shepperd's method)."""
    r = np.asarray(r, np.float64)
    tr = r[0, 0] + r[1, 1] + r[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    q = np.asarray(q, np.float64)
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


def matrix_from_quat(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(q0, q1, t: float) -> np.ndarray:
    """Shortest-arc spherical interpolation of two unit quaternions (x, y, z, w)."""
    a, b = np.asarray(q0, np.float64), np.asarray(q1, np.float64)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    d = float(np.dot(a, b))
    if d < 0.0:                      # q and -q are one rotation: take the short way round
        b, d = -b, -d
    if d > 0.9995:                   # nearly equal: normalised lerp, no division by sin(~0)
        out = a + t * (b - a)
    else:
        th = math.acos(d)
        out = (math.sin((1.0 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)
    out /= np.linalg.norm(out)
    return -out if out[3] < 0 else out


def euler_deg(r) -> Tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees for R = Rz(roll) Ry(-yaw) Rx(pitch).

    Select the equivalent branch with |pitch| <= 90 degrees. Without that branch
    correction, yaw folds at +/-90 and pitch/roll jump by 180 degrees.
    """
    r = np.asarray(r, np.float64)
    phi = math.asin(max(-1.0, min(1.0, -r[2, 0])))
    yaw = -math.degrees(phi)
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    if pitch > 90.0:
        yaw, pitch, roll = 180.0 - yaw, pitch - 180.0, roll - 180.0
    elif pitch < -90.0:
        yaw, pitch, roll = -180.0 - yaw, pitch + 180.0, roll + 180.0
    else:
        return yaw, pitch, roll
    return (yaw + 180.0) % 360.0 - 180.0, pitch, (roll + 180.0) % 360.0 - 180.0


# ── 2-D similarity ────────────────────────────────────────────────────────────────────────────────────────────────────
def similarity(src, dst, weights=None, sar: float = 1.0) -> np.ndarray:
    """2x3 least-squares similarity (no reflection) taking `src` onto `dst`, optionally weighted.

    Unweighted it is the problem `face_util.estimate_norm` solves by SVD (the complex closed form, as in
    trajectory_cache.similarity_matrices). `sar` != 1 fits in display space and maps back to the pixel raster, as
    estimate_norm does."""
    src = np.asarray(src, np.float64).reshape(-1, 2).copy()
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    use_sar = abs(float(sar) - 1.0) > 0.005
    if use_sar:
        src[:, 0] *= float(sar)
    w = np.ones(len(src)) if weights is None else np.clip(np.asarray(weights, np.float64), 0.0, None)
    w = w / max(w.sum(), 1e-12)
    zs = src[:, 0] + 1j * src[:, 1]
    zd = dst[:, 0] + 1j * dst[:, 1]
    cs, cd = (w * zs).sum(), (w * zd).sum()
    a = (w * np.conj(zs - cs) * (zd - cd)).sum() / max((w * np.abs(zs - cs) ** 2).sum(), 1e-12)
    t = cd - a * cs
    m = np.array([[a.real, -a.imag, t.real], [a.imag, a.real, t.imag]])
    if use_sar:
        m[:, 0] *= float(sar)
    return m


def invert_affine(m) -> np.ndarray:
    m = np.asarray(m, np.float64)
    a = m[:, :2]
    inv = np.linalg.inv(a)
    return np.hstack([inv, -inv @ m[:, 2:3]])


def apply_affine(m, pts) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    m = np.asarray(m, np.float64)
    return pts @ m[:, :2].T + m[:, 2]


# ── roll pre-orientation ──────────────────────────────────────────────────────────────────────────────────────────────
def roll_from_kps(kps) -> float:
    """In-plane roll (degrees, clockwise +) from 5 keypoints, from the eye-centre -> mouth-centre axis only.

    Independent of which eye / mouth corner the detector labelled first, so a mirrored labelling cannot flip it."""
    k = np.asarray(kps, np.float64).reshape(5, 2)
    d = k[3:5].mean(0) - k[0:2].mean(0)
    return math.degrees(math.atan2(-d[0], d[1]))


def upright_order_kps(kps, roll_deg: Optional[float] = None) -> np.ndarray:
    """The 5 keypoints relabelled as for an upright face: eyes and mouth corners left-to-right in the face's own
    upright frame (what estimate_norm's templates assume). Coordinates are untouched; only the order of each pair."""
    k = np.asarray(kps, np.float32).reshape(5, 2).copy()
    roll = roll_from_kps(k) if roll_deg is None else float(roll_deg)
    rz = rot_z(-roll)[:2, :2]
    up = (k.astype(np.float64) - k.mean(0)) @ rz.T
    for i, j in ((0, 1), (3, 4)):
        if up[i, 0] > up[j, 0]:
            k[[i, j]] = k[[j, i]]
    return k


def upright_window(center, size_px: float, roll_deg: float, out: int) -> np.ndarray:
    """2x3 affine frame -> an `out` x `out` window of side `size_px` frame pixels around `center`, rotated by -roll
    so the face in it is upright. Its inverse maps window points back to the frame (the +roll is composed there)."""
    s = float(out) / float(size_px)
    r = rot_z(-roll_deg)[:2, :2] * s
    c = np.asarray(center, np.float64).reshape(2)
    return np.hstack([r, (np.array([out / 2.0, out / 2.0]) - r @ c)[:, None]])


# ── packed per-face state ─────────────────────────────────────────────────────────────────────────────────────────────
def pack(quat, scale, trans, alpha_shp, alpha_exp, kps_fit) -> np.ndarray:
    v = np.zeros(PACKED_LEN, np.float32)
    v[_Q], v[_S], v[_T] = quat, scale, trans
    v[_SHP], v[_EXP], v[_KPS] = alpha_shp, alpha_exp, np.asarray(kps_fit, np.float32).reshape(-1)
    return v


def valid_packed(v) -> bool:
    """A fitted pose with a usable quaternion and positive scale."""
    if v is None:
        return False
    v = np.asarray(v)
    return bool(v.shape == (PACKED_LEN,) and np.isfinite(v).all()
                and v[_S] > 0 and np.max(np.abs(v[_Q])) > 1e-8)


def unpack(v):
    v = np.asarray(v, np.float32)
    return (v[_Q].astype(np.float64), float(v[_S]), v[_T].astype(np.float64), v[_SHP], v[_EXP],
            v[_KPS].reshape(5, 2).astype(np.float64))


def replace_on(v, kps_now) -> Tuple[np.ndarray, float, np.ndarray]:
    """(R, s, t) of packed state `v` moved onto `kps_now`: the 2-D similarity kps_fit -> kps_now (smoothing,
    gap-fill, flow) is an in-plane rotation + scale + shift, so it composes exactly with a weak-perspective pose."""
    q, s, t, _shp, _exp, kps_fit = unpack(v)
    r = matrix_from_quat(q)
    if kps_now is None:
        return r, s, t
    m = similarity(kps_fit, kps_now)
    a = math.hypot(m[0, 0], m[1, 0])
    phi = math.degrees(math.atan2(m[1, 0], m[0, 0]))
    t2 = apply_affine(m, t[:2])[0]
    return rot_z(phi) @ r, s * a, np.array([t2[0], t2[1], t[2] * a])


def interpolate_packed(va, vb, w: float) -> np.ndarray:
    """Packed state between two observations: slerp on the rotation, lerp on everything else."""
    qa, sa, ta, pa, ea, ka = unpack(va)
    qb, sb, tb, pb, eb, kb = unpack(vb)
    lerp = lambda x, y: (1.0 - w) * np.asarray(x, np.float64) + w * np.asarray(y, np.float64)  # noqa: E731
    return pack(slerp(qa, qb, w), lerp(sa, sb), lerp(ta, tb), lerp(pa, pb), lerp(ea, eb), lerp(ka, kb))


# ── rasterization ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _fill_holes(m: np.ndarray) -> np.ndarray:
    g = m.shape[0]
    pad = np.zeros((g + 2, g + 2), np.uint8)
    pad[1:-1, 1:-1] = m
    flood = pad.copy()
    cv2.floodFill(flood, np.zeros((g + 4, g + 4), np.uint8), (0, 0), 1)
    return (pad | (1 - flood))[1:-1, 1:-1]


def rasterize(xy, depth, facing, size: int, grid: int = RASTER_GRID):
    """Silhouette (uint8 0/1) and self-occlusion (float32, 1 = hidden) maps of a projected point mesh, size x size,
    plus each point's z-buffer pass (True where it is the nearest surface in its cell, within a tolerance).

    Points are splatted on a `grid` x `grid` lattice: the silhouette is the closed, hole-filled cover; the occlusion
    value of a cell is 1 - smoothstep(0, FACING_EDGE, facing) of its NEAREST point (an analytic z-buffer per cell)."""
    xy = np.asarray(xy, np.float64)
    k = grid / float(size)
    gx = np.floor(xy[:, 0] * k).astype(np.int64)
    gy = np.floor(xy[:, 1] * k).astype(np.int64)
    inside = (gx >= 0) & (gx < grid) & (gy >= 0) & (gy < grid)
    cell = np.full(len(xy), -1, np.int64)
    cell[inside] = gy[inside] * grid + gx[inside]
    zpass = np.zeros(len(xy), bool)
    cover = np.zeros(grid * grid, np.uint8)
    vis = np.zeros(grid * grid, np.float32)
    if inside.any():
        idx = np.nonzero(inside)[0]
        order = idx[np.lexsort((depth[idx], cell[idx]))]          # by cell, nearest first
        cs = cell[order]
        first = np.r_[True, cs[1:] != cs[:-1]]
        near = order[first]
        cover[cell[idx]] = 1
        vis[cell[near]] = smoothstep(0.0, FACING_EDGE, facing[near])
        zmin = np.full(grid * grid, np.inf)
        zmin[cell[near]] = depth[near]
        span = float(np.ptp(depth[idx])) or 1.0
        zpass[idx] = depth[idx] <= zmin[cell[idx]] + 0.03 * span
    cover = cover.reshape(grid, grid)
    sil = _fill_holes(cv2.morphologyEx(cover, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    vis = vis.reshape(grid, grid)
    # cells the closing filled have no point: take their neighbours' value; then a median against the single-cell
    # z-buffer dropouts a sparse splat leaves at grazing angles (the far surface showing through one cell)
    vis = np.where((cover == 0) & (sil == 1), cv2.dilate(vis, np.ones((3, 3), np.uint8)), vis)
    vis = cv2.medianBlur(vis.astype(np.float32), 5)
    up = cv2.resize(sil.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    sil_u8 = (up >= 0.5).astype(np.uint8)
    occ = 1.0 - cv2.resize(vis, (size, size), interpolation=cv2.INTER_LINEAR)
    occ = np.where(sil_u8 > 0, occ, 1.0).astype(np.float32)
    return sil_u8, occ, zpass


def normal_map(packed, kps_now, mesh, m_frame_to_crop, size: int, grid: int = RASTER_GRID) -> np.ndarray:
    """(size, size, 3) float32 view-space surface normals of the posed mesh in the crop `m_frame_to_crop`
    (x right, y down, z away: a surface facing the camera has z < 0); zeros off the face."""
    r, s, t = replace_on(packed, kps_now)
    _q, _s, _t, shp, exp, _k = unpack(packed)
    view = s * (mesh.vertices(shp, exp).astype(np.float64) @ r.T) + np.array([t[0], t[1], 0.0])
    normals = mesh.normals @ r.T
    xy = apply_affine(m_frame_to_crop, view[:, :2]) * (grid / float(size))
    cell = np.floor(xy).astype(np.int64)
    front = np.nonzero(((cell >= 0) & (cell < grid)).all(1) & (normals[:, 2] < 0.0))[0]
    out = np.zeros((grid, grid, 3), np.float32)
    far_first = front[np.argsort(-view[front, 2])]          # nearest last, so it wins the cell
    out[cell[far_first, 1], cell[far_first, 0]] = normals[far_first]
    out = cv2.GaussianBlur(out, (5, 5), 1.0)                # fills the gaps of the sparse splat
    length = np.linalg.norm(out, axis=2, keepdims=True)
    out = np.where(length > 0.2, out / np.maximum(length, 1e-6), 0.0).astype(np.float32)
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_LINEAR)


def silhouette_keep(sil_u8: np.ndarray, feather_px: float) -> np.ndarray:
    """A feathered keep-map whose support lies strictly inside the silhouette (>= 2 px from its edge, so a linear
    warp to the frame cannot reach past it) and inside the crop (the crop edge counts as outside: past it there is
    no swap): erode past the blur's reach, then blur with a (2r + 1)-square kernel. float32 in [0, 1]."""
    r = max(1, int(round(feather_px)))
    e = int(math.ceil(r * math.sqrt(2.0))) + 2          # a separable blur reaches r * sqrt(2) along the diagonals
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1))
    inner = cv2.erode(sil_u8.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
    return cv2.GaussianBlur(inner, (2 * r + 1, 2 * r + 1), r / 2.0)


# ── the contract ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _ro(a, dtype):
    a = np.array(a, dtype=dtype, copy=True)
    a.flags.writeable = False
    return a


@dataclass(frozen=True)
class FaceGeometry:
    rotation_mat: np.ndarray            # (3, 3) float32, SO(3), head -> view
    quat_xyzw: np.ndarray               # (4,) float32, unit, w >= 0
    translation: np.ndarray             # (3,) float32: frame x, y of the head origin; z = focal_length / scale
    focal_length: float                 # nominal, pixels (max frame side); weak perspective has no true focal
    scale: float                        # frame pixels per head-model unit
    kps_5_upright: np.ndarray           # (5, 2) float32, frame pixels, upright label order
    kps_68_2d: np.ndarray               # (68, 2) float32, frame pixels (3DMM landmarks)
    landmark_visibility: np.ndarray     # (68,) float32 in [0, 1]
    silhouette_mask: Optional[np.ndarray]       # (S, S) uint8 0/1, crop space under M_frame_to_crop; None = not built
    self_occlusion_mask: Optional[np.ndarray]   # (S, S) float32 in [0, 1], 1 = self-occluded / grazing; None = not built
    roll_pre_rot_deg: float             # the roll the face was pre-oriented by before landmarking
    M_frame_to_crop: np.ndarray         # (2, 3) float64
    M_crop_to_frame: np.ndarray         # (2, 3) float64
    crop_size: int
    template: str
    align_weight: float                 # smoothstep weight of the 3-D anchor template (0 = estimate_norm exactly)
    normal_map_3d: Optional[np.ndarray] = field(default=None)   # filled on demand by normal_map() (ultra refiner)
    # (68,) cosine between each landmark's normal and the view ray, no z-buffer: smooth in the rotation, which the pose
    # gates need (the z-buffer flips a landmark in one step; see test_self_occlusion_is_smooth_and_monotonic_in_yaw).
    landmark_facing: Optional[np.ndarray] = field(default=None)

    @property
    def yaw_deg(self) -> float:
        return euler_deg(self.rotation_mat)[0]

    @property
    def pitch_deg(self) -> float:
        return euler_deg(self.rotation_mat)[1]

    @property
    def roll_deg(self) -> float:
        return euler_deg(self.rotation_mat)[2]

    def silhouette_weight(self) -> float:
        return smoothstep(SIL_YAW0, SIL_YAW1, abs(self.yaw_deg))

    def silhouette_keep_at(self, feather_frac: float = 0.02) -> Optional[np.ndarray]:
        """The strictly-inside keep map in crop space (feather = feather_frac of the crop side), or None when the
        clamp is off for this pose. The matte multiplier is 1 - silhouette_weight() * (1 - keep)."""
        if self.silhouette_mask is None or self.silhouette_weight() <= 0.0:
            return None
        return silhouette_keep(self.silhouette_mask, feather_frac * self.crop_size)

    # ── pose gates (restores and the far-eye enhancer damping) ──
    def region_facing(self, rows) -> float:
        return float(np.mean(self.landmark_facing[list(rows)]))

    def eye_restore_gates(self) -> Tuple[float, float]:
        """restore_original_eyes strength per eye, in kps order (image-left eye first, the mesh's 36-41)."""
        y, p = self.yaw_deg, self.pitch_deg
        return restore_gate(y, p, self.region_facing(EYE_L)), restore_gate(y, p, self.region_facing(EYE_R))

    def mouth_restore_gate(self) -> float:
        return restore_gate(self.yaw_deg, self.pitch_deg, self.region_facing(MOUTH))

    def far_eye_amount(self):
        """(landmark rows of the far eye, damping amount 0..1 at its centre)."""
        rows = EYE_R if self.yaw_deg > 0.0 else EYE_L
        return rows, 1.0 - smoothstep(*DAMP_FACING, self.region_facing(rows))

    def far_eye_damping(self, out_size: int) -> Optional[np.ndarray]:
        """(out_size, out_size) float32 in [0, 1] in crop space: how much of the enhancer to take back toward the swap
        over the FAR eye, = 1 - smoothstep(DAMP_FACING, its facing) on a soft ellipse around its 6 landmarks. None when
        it is not foreshortened (frontal faces: zero cost, output untouched).

        The far eye is the one +yaw turns away (the image-right eye, 42-47, for +yaw): both eye sockets' normals face
        the same way, so facing alone cannot tell near from far; the nose hides the far one. Picking by the sign of
        yaw is still C1: the amount is 0 on both sides of yaw 0 (facing ~0.8 frontal, DAMP_FACING ends at 0.7).
        The support is the ellipse, not self_occlusion_mask: the z-buffered map moves in one-cell steps as the head
        turns, a discontinuity in yaw."""
        rows, a = self.far_eye_amount()
        if a <= 0.0:
            return None
        k = float(out_size) / float(self.crop_size)
        e = apply_affine(self.M_frame_to_crop, self.kps_68_2d[list(rows)]) * k
        c = e.mean(0)
        r = max(float(np.ptp(e[:, 0])), 2.0)                   # the eye's own width sets the window
        yy, xx = np.mgrid[0:out_size, 0:out_size].astype(np.float32) + 0.5
        d2 = ((xx - c[0]) ** 2 + ((yy - c[1]) * 1.6) ** 2) / (r * r)
        return (a * np.exp(-2.0 * d2)).astype(np.float32)

    @classmethod
    def build(cls, packed, kps_now, mesh, crop_size: int, template: str, frame_shape: Sequence[int],
              sar: Optional[float] = None, roll_pre_rot_deg: float = 0.0, full: bool = False,
              kps_weights=None) -> "FaceGeometry":
        """From packed 3DMM state (`face['_geom']`), the face's current (smoothed) keypoints in their upright label
        order (the detector's, or face_util's pre-orientation), the mesh, and the crop the swap will use.

        The two crop-space maps are rasterized only when the silhouette clamp is live (|yaw| > SIL_YAW0) or `full`;
        otherwise they are None and landmark visibility is the facing term alone (most frames: frontal faces)."""
        from roop.face_util import estimate_norm, swap_template_points
        kps = np.asarray(kps_now, np.float64).reshape(5, 2)
        r, s, t = replace_on(packed, kps)
        _q, _s, _t, shp, exp, _k = unpack(packed)
        yaw, _pitch, roll = euler_deg(r)
        offset = np.array([t[0], t[1], 0.0])

        # Alignment: estimate_norm on the detector keypoints, with its template moved to where the 5 anchors of the
        # mean head land at THIS yaw / pitch (in-plane roll is the fit's own job; the move is centred so the crop
        # does not slide) and the far-side anchors down-weighted by how much of them faces the camera.
        # `kps_weights`: per-keypoint occluder confidence (visibility_alignment), None = all seen.
        w_al = smoothstep(ALIGN_YAW0, ALIGN_YAW1, abs(yaw))
        if w_al < 1e-9:                     # the ramp's foot (float noise at exactly ALIGN_YAW0 included): estimate_norm
            w_al = 0.0
            m = np.asarray(estimate_norm(np.asarray(kps_now, np.float32), crop_size, template, sar=sar,
                                         weights=kps_weights), np.float64)
        else:
            dst = np.asarray(swap_template_points(crop_size, template), np.float64)
            a0 = mesh.anchors[:, :2]
            a1 = (mesh.anchors @ (rot_z(-roll) @ r).T)[:, :2]
            s0 = similarity(a0, dst)
            disp = (a1 - a0) @ s0[:, :2].T
            disp -= disp.mean(0)
            vis5 = smoothstep(0.0, FACING_EDGE, -(mesh.anchor_normals @ r.T)[:, 2])
            if sar is None:
                import roop.globals
                sar = float(getattr(roop.globals, "video_sar", 1.0) or 1.0)
            # floored: past ~90 degrees no anchor faces the camera, and all-zero weights have no solution
            w5 = np.maximum(1.0 - w_al * (1.0 - vis5), 0.1)
            if kps_weights is not None:
                w5 = w5 * np.asarray(kps_weights, np.float64).reshape(5)
            m = similarity(kps, dst + w_al * disp, w5, sar=sar)
        m_inv = invert_affine(m)

        kp = mesh.kp_rows
        facing_kp = -(mesh.normals[kp] @ r.T)[:, 2]
        view_kp = s * (mesh.vertices(shp, exp, kp).astype(np.float64) @ r.T) + offset
        vis68 = smoothstep(0.0, FACING_EDGE, facing_kp)
        sil = occ = None
        if full or smoothstep(SIL_YAW0, SIL_YAW1, abs(yaw)) > 0.0:
            view = s * (mesh.vertices(shp, exp).astype(np.float64) @ r.T) + offset
            facing = -(mesh.normals @ r.T)[:, 2]
            sil, occ, zpass = rasterize(apply_affine(m, view[:, :2]), view[:, 2], facing, crop_size)
            vis68 = vis68 * zpass[kp]
        focal = float(max(frame_shape[0], frame_shape[1]))
        return cls(
            rotation_mat=_ro(r, np.float32), quat_xyzw=_ro(quat_from_matrix(r), np.float32),
            translation=_ro([t[0], t[1], focal / max(s, 1e-9)], np.float32), focal_length=focal, scale=float(s),
            kps_5_upright=_ro(kps, np.float32), kps_68_2d=_ro(view_kp[:, :2], np.float32),
            landmark_visibility=_ro(vis68, np.float32),
            silhouette_mask=None if sil is None else _ro(sil, np.uint8),
            self_occlusion_mask=None if occ is None else _ro(occ, np.float32), roll_pre_rot_deg=float(roll_pre_rot_deg),
            M_frame_to_crop=_ro(m, np.float64), M_crop_to_frame=_ro(m_inv, np.float64),
            crop_size=int(crop_size), template=str(template), align_weight=float(w_al),
            landmark_facing=_ro(facing_kp, np.float32))
