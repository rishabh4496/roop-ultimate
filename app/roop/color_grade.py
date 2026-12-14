"""The frame colour grade: temperature / tint, lift / gamma / gain, skin-protected vibrance and a
user ``.cube``, composed into ONE 3D LUT.

Why one LUT: before this module only ``lut_path`` / ``lut_bake`` reached a render (ffmpeg ``lut3d``).
Every other grading key was stored on ``roop.globals`` and read by nothing but React UI 1.0's WebGL
shader, so a graded preview rendered ungraded. Composing the whole grade into a ``.cube`` means the
preview (PIL trilinear) and the render (ffmpeg ``lut3d``) apply the same mapping, with no per-frame
Python. The maths mirrors ``react-ui/src/components/faceswap/webgl2GradingPipeline.js``.

``lut_bake`` keeps its meaning: off = the grade is shown on the preview only; on = it is baked into
the rendered output.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
from typing import Mapping, Optional

import numpy as np

from roop.degrade import swallowed

#: key -> neutral value. ``lut_opacity`` only matters when a user LUT is loaded.
DEFAULTS = {
    'color_temperature': 0.0,
    'color_tint': 0.0,
    'color_vibrance': 0.0,
    'color_skin_protect': 1.0,
    'lift_m': 0.0,
    'gamma_m': 1.0,
    'gain_m': 1.0,
    'lut_opacity': 1.0,
}
RANGES = {
    'color_temperature': (-1.0, 1.0),
    'color_tint': (-1.0, 1.0),
    'color_vibrance': (-1.0, 1.0),
    'color_skin_protect': (0.0, 1.0),
    'lift_m': (-0.5, 0.5),
    'gamma_m': (0.2, 2.5),
    'gain_m': (0.0, 2.5),
    'lut_opacity': (0.0, 1.0),
}
SIZE = 33
MAX_USER_SIZE = 129
LUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'luts')
COMPOSED_DIR = os.path.join(LUT_DIR, '.composed')

_lock = threading.RLock()
_tables: dict = {}          # cube path -> (mtime_ns, size, filter)


def params_from(payload: Mapping, cfg=None) -> dict:
    """The grade parameters of a request: the payload's value, else the saved setting, else neutral.

    ``color_lift`` / ``color_gamma`` / ``color_gain`` were the names the API read before the keys
    were reconciled with Settings (``lift_m`` ...); an old payload that carries them still works."""
    legacy = {'lift_m': 'color_lift', 'gamma_m': 'color_gamma', 'gain_m': 'color_gain'}
    out = {}
    for key, neutral in DEFAULTS.items():
        value = payload.get(key) if payload else None
        if value is None and payload and key in legacy:
            value = payload.get(legacy[key])
        if value is None:
            value = getattr(cfg, key, neutral) if cfg is not None else neutral
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = neutral
        if not math.isfinite(value):
            value = neutral
        lo, hi = RANGES[key]
        out[key] = min(hi, max(lo, value))
    return out


def is_neutral(params: Mapping) -> bool:
    """True when the sliders change nothing (a user LUT is judged separately)."""
    return (abs(params['color_temperature']) < 1e-6 and abs(params['color_tint']) < 1e-6
            and abs(params['color_vibrance']) < 1e-6 and abs(params['lift_m']) < 1e-6
            and abs(params['gamma_m'] - 1.0) < 1e-6 and abs(params['gain_m'] - 1.0) < 1e-6)


# ── .cube ────────────────────────────────────────────────────────────────────
def parse_cube(path: str) -> dict:
    """``{size, table, domain_min, domain_max}``; ``table`` is (size, size, size, 3) indexed [b, g, r].

    Raises ValueError on anything that is not a usable 3D LUT."""
    size = 0
    domain_min = [0.0, 0.0, 0.0]
    domain_max = [1.0, 1.0, 1.0]
    values = []
    with open(path, encoding='utf-8', errors='replace') as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            head = line.split(None, 1)[0].upper()
            if head == 'TITLE':
                continue
            if head == 'LUT_1D_SIZE':
                raise ValueError('a 1D LUT is not supported; load a 3D .cube (LUT_3D_SIZE)')
            if head == 'LUT_3D_SIZE':
                try:
                    size = int(line.split()[1])
                except (IndexError, ValueError):
                    raise ValueError('LUT_3D_SIZE has no number') from None
                if not 2 <= size <= MAX_USER_SIZE:
                    raise ValueError(f'LUT_3D_SIZE {size} is outside 2..{MAX_USER_SIZE}')
                continue
            if head in ('DOMAIN_MIN', 'DOMAIN_MAX'):
                try:
                    triple = [float(v) for v in line.split()[1:4]]
                except ValueError:
                    raise ValueError(f'{head} is not three numbers') from None
                if len(triple) != 3 or not all(math.isfinite(v) for v in triple):
                    raise ValueError(f'{head} is not three finite numbers')
                if head == 'DOMAIN_MIN':
                    domain_min = triple
                else:
                    domain_max = triple
                continue
            if head[0].isalpha():
                continue                                  # vendor keywords
            parts = line.split()
            if len(parts) < 3:
                raise ValueError(f'bad LUT row: {line[:40]!r}')
            try:
                values.append((float(parts[0]), float(parts[1]), float(parts[2])))
            except ValueError:
                raise ValueError(f'bad LUT row: {line[:40]!r}') from None
    if not size:
        raise ValueError('not a 3D .cube file: LUT_3D_SIZE is missing')
    if len(values) != size ** 3:
        raise ValueError(f'LUT has {len(values)} rows, LUT_3D_SIZE {size} needs {size ** 3}')
    if any(a >= b for a, b in zip(domain_min, domain_max)):
        raise ValueError('DOMAIN_MIN must be below DOMAIN_MAX on every channel')
    table = np.asarray(values, np.float32).reshape(size, size, size, 3)
    if not np.all(np.isfinite(table)):
        raise ValueError('the LUT contains non-finite values')
    return {'size': size, 'table': table, 'domain_min': domain_min, 'domain_max': domain_max}


def sample_cube(rgb: np.ndarray, cube: Mapping) -> np.ndarray:
    """Trilinear lookup of (N, 3) RGB in a parsed cube."""
    size = cube['size']
    table = cube['table']
    lo = np.asarray(cube['domain_min'], np.float32)
    hi = np.asarray(cube['domain_max'], np.float32)
    pos = (np.clip(rgb, lo, hi) - lo) / (hi - lo) * (size - 1)
    base = np.clip(np.floor(pos).astype(np.int32), 0, size - 2)
    frac = pos - base
    r0, g0, b0 = base[:, 0], base[:, 1], base[:, 2]
    fr, fg, fb = frac[:, 0:1], frac[:, 1:2], frac[:, 2:3]
    out = np.zeros_like(rgb, dtype=np.float32)
    for db in (0, 1):
        wb = fb if db else 1.0 - fb
        for dg in (0, 1):
            wg = fg if dg else 1.0 - fg
            for dr in (0, 1):
                wr = fr if dr else 1.0 - fr
                out += table[b0 + db, g0 + dg, r0 + dr] * (wr * wg * wb)
    return out


# ── The maths (matches the v1 shader) ────────────────────────────────────────
def _srgb_to_linear(c):
    return np.where(c >= 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)


def _linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c >= 0.0031308, 1.055 * np.power(c, 1.0 / 2.4) - 0.055, c * 12.92)


def _rgb_to_hsv(c):
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    mx = c.max(axis=1)
    mn = c.min(axis=1)
    d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-10
    is_r = nz & (mx == r)
    is_g = nz & (mx == g) & ~is_r
    is_b = nz & ~is_r & ~is_g
    h[is_r] = ((g[is_r] - b[is_r]) / d[is_r]) % 6.0
    h[is_g] = (b[is_g] - r[is_g]) / d[is_g] + 2.0
    h[is_b] = (r[is_b] - g[is_b]) / d[is_b] + 4.0
    s = np.where(mx > 1e-10, d / np.maximum(mx, 1e-10), 0.0)
    return h / 6.0, s, mx


def _hsv_to_rgb(h, s, v):
    out = np.empty((h.size, 3), np.float32)
    for i, offset in enumerate((5.0, 3.0, 1.0)):
        k = (offset + h * 6.0) % 6.0
        out[:, i] = v - v * s * np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0)
    return out


def grade_rgb(rgb: np.ndarray, params: Mapping, user_cube: Optional[Mapping] = None) -> np.ndarray:
    """(N, 3) sRGB in [0, 1] -> graded (N, 3). Order: temp/tint and LGG in linear, then vibrance, then LUT."""
    lin = _srgb_to_linear(np.asarray(rgb, np.float32))
    temp, tint = params['color_temperature'], params['color_tint']
    shift = np.array([0.0, 0.0, 0.0], np.float32)
    if temp > 0:
        shift[0] += temp * 0.28
        shift[2] -= temp * 0.22
    elif temp < 0:
        shift[0] += temp * 0.20
        shift[2] -= temp * 0.30
    shift[1] -= tint * 0.25
    shift[0] += tint * 0.125
    shift[2] += tint * 0.125
    lin = np.maximum(lin + shift, 0.0)

    lifted = np.maximum(lin + params['lift_m'] * (1.0 - lin), 0.0)
    gained = np.maximum(lifted * params['gain_m'], 0.0)
    out = _linear_to_srgb(np.power(gained, 1.0 / max(params['gamma_m'], 0.01)))

    vibrance = params['color_vibrance']
    if abs(vibrance) >= 0.001:
        h, s, v = _rgb_to_hsv(out)
        dist = np.abs(h * 360.0 - 35.0)
        dist = np.where(dist > 180.0, 360.0 - dist, dist)
        t = np.clip((dist - 12.0) / 13.0, 0.0, 1.0)
        skin = 1.0 - t * t * (3.0 - 2.0 * t)
        eff = vibrance * (1.0 - s) * (1.0 - skin * params['color_skin_protect'])
        out = _hsv_to_rgb(h, np.clip(s * (1.0 + eff), 0.0, 1.0), v)

    if user_cube is not None and params['lut_opacity'] > 0.0:
        mapped = sample_cube(out.astype(np.float32), user_cube)
        out = out + (mapped - out) * params['lut_opacity']
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _identity_grid(size: int) -> np.ndarray:
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing='ij')
    return np.stack([r, g, b], axis=-1).reshape(-1, 3)


def write_cube(path: str, table: np.ndarray, size: int, title: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.grade-', suffix='.cube', dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as fh:
            fh.write(f'TITLE "{title}"\nLUT_3D_SIZE {size}\n')
            np.savetxt(fh, table.reshape(-1, 3), fmt='%.6f')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _user_cube(path: str) -> Optional[dict]:
    if not path or not os.path.isfile(path):
        if path:
            print(f'[Grade] LUT not found, ignored: {path}', flush=True)
        return None
    try:
        return parse_cube(path)
    except (OSError, ValueError) as exc:
        swallowed('color_grade:user_cube', exc, 'the LUT is ignored')
        print(f'[Grade] LUT refused, ignored: {os.path.basename(path)}: {exc}', flush=True)
        return None


def effective_lut(params: Mapping, user_path: str = '') -> str:
    """The one ``.cube`` that expresses this grade, or '' when the grade changes nothing.

    A user LUT at full opacity with neutral sliders is returned as is (the pre-existing render path,
    unchanged); anything else is composed once into ``luts/.composed/<hash>.cube``."""
    user_path = str(user_path or '')
    user = _user_cube(user_path)
    if is_neutral(params):
        if user is None or params['lut_opacity'] <= 0.0:
            return ''
        if params['lut_opacity'] >= 1.0:
            return os.path.abspath(user_path)
    stat = os.stat(user_path) if user is not None else None
    key = json.dumps([1, {k: round(float(params[k]), 5) for k in DEFAULTS},
                      [os.path.abspath(user_path), stat.st_size, stat.st_mtime_ns] if stat else None],
                     sort_keys=True)
    path = os.path.join(COMPOSED_DIR, hashlib.sha1(key.encode('utf-8')).hexdigest()[:16] + '.cube')
    with _lock:
        if not os.path.isfile(path):
            size = max(SIZE, min(65, user['size'])) if user is not None else SIZE
            write_cube(path, grade_rgb(_identity_grid(size), params, user), size, 'roop grade')
    return path


def _pil_filter(path: str):
    from PIL import ImageFilter

    stat = os.stat(path)
    with _lock:
        cached = _tables.get(path)
        if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            return cached[2]
    cube = parse_cube(path)
    size = cube['size']
    table = cube['table'].reshape(-1, 3)
    if cube['domain_min'] != [0.0, 0.0, 0.0] or cube['domain_max'] != [1.0, 1.0, 1.0] or size > 65:
        size = 65
        table = sample_cube(_identity_grid(size), cube)
    filt = ImageFilter.Color3DLUT(size, np.clip(table, 0.0, 1.0).reshape(-1).tolist())
    with _lock:
        if len(_tables) > 8:
            _tables.clear()
        _tables[path] = (stat.st_mtime_ns, stat.st_size, filt)
    return filt


def apply_bgr(frame: np.ndarray, cube_path: str) -> np.ndarray:
    """`frame` (BGR uint8) through `cube_path`; the frame unchanged when there is no LUT or it fails."""
    if frame is None or not cube_path or not os.path.isfile(cube_path):
        return frame
    try:
        from PIL import Image

        rgb = np.ascontiguousarray(frame[:, :, 2::-1])
        graded = np.asarray(Image.fromarray(rgb).filter(_pil_filter(cube_path)))
        return np.ascontiguousarray(graded[:, :, ::-1])
    except Exception as exc:
        swallowed('color_grade:apply_bgr', exc, 'the frame is left ungraded')
        return frame
