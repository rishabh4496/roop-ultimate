"""Stage 5 photometric / lens realism gates: cast shadows in linear light, HDR highlights, lens MTF + grain,
lip-sync custody of the inner mouth, and the per-face cost of all of it (CPU: the compositor is host-side)."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from roop import hdr_color, mouth_custody
from roop.compositor import _chromatic, camera_match, crop_grade
from roop.eyelid_preserver import transfer_catchlights
from roop.grain_match import lateral_shift, noise_sigma
from roop.light_harmonizer import shading_ratio_transfer
from roop.mask_engine import SIZE, build_mask
from roop.ProcessOptions import STAGE5_FLAGS, ProcessOptions
from roop.stage4_settings import Stage4Settings, values

SKIN = np.array([0.18, 0.28, 0.45], np.float32)          # linear BGR, a mid skin tone
REC709 = np.array([0.0722, 0.7152, 0.2126], np.float32)
ALL_ON = SimpleNamespace(**{key: True for key in STAGE5_FLAGS})


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


def _skin(seed, shape=(SIZE, SIZE)):
    rng = np.random.default_rng(seed)
    texture = cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), 1.2)
    return SKIN * (1.0 + 0.06 * texture)[..., None]


def _hue_deg(lin):
    """CIELAB hue angle of linear Rec.709 BGR (computed from linear light, so the probe adds no curve of its own)."""
    rgb = lin[..., ::-1].astype(np.float64)
    xyz = rgb @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
    xyz /= [0.95047, 1.0, 1.08883]
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.degrees(np.arctan2(200 * (f[..., 1] - f[..., 2]), 500 * (f[..., 0] - f[..., 1])))


def _settings(**overrides):
    base = {"stage4_color_mode": "none", "stage4_lighting_strength": 0, "dynamic_detail_strength": 0,
            "stage4_acuity_strength": 0, "stage4_grain_strength": 0}
    base.update(overrides)
    return Stage4Settings.from_values(values(base))


def _bundle():
    ones = np.ones((SIZE, SIZE), np.float32)
    return build_mask(ones, np.ones((SIZE, SIZE), np.uint8), ones, gaussian_blur=0)


# 1) cast shadows ----------------------------------------------------------------------------------------------------

def test_shadow_strip_transfers_proportionally_with_under_two_degrees_hue_drift():
    face, plate = _skin(2), _skin(1)
    plate[100:140] *= 0.4                                  # a hat brim / window blind across the target
    sample = np.ones((SIZE, SIZE), bool)
    out = shading_ratio_transfer(face, plate, sample, np.ones((SIZE, SIZE), np.float32))
    strip, lit = (slice(108, 132), slice(40, 216)), (slice(20, 60), slice(40, 216))
    assert (out[strip] @ REC709).mean() / (face[strip] @ REC709).mean() == pytest.approx(0.4, abs=0.03)
    assert (out[lit] @ REC709).mean() / (face[lit] @ REC709).mean() == pytest.approx(1.0, abs=0.03)
    drift = np.abs((_hue_deg(out[strip]) - _hue_deg(face[strip]) + 180) % 360 - 180)
    assert drift.max() < 2.0


def test_crop_grade_runs_the_shadow_transfer_only_when_the_flag_is_on():
    face, plate = _skin(2), _skin(1)
    plate[100:140] *= 0.4
    face_code = np.rint(hdr_color.linear_to_view(face)).astype(np.uint8)
    plate_code = np.rint(hdr_color.linear_to_view(plate)).astype(np.uint8)
    bundle = _bundle()
    args = (face_code, plate_code, bundle, bundle.final_alpha, None, _settings())
    off = crop_grade(*args, options=SimpleNamespace(hdr_cast_shadow_transfer=False))
    on = crop_grade(*args, options=SimpleNamespace(hdr_cast_shadow_transfer=True))
    np.testing.assert_array_equal(off, face_code)
    strip = (slice(108, 132), slice(40, 216))
    ratio = (hdr_color.view_to_linear(on[strip]) @ REC709).mean() / (face[strip] @ REC709).mean()
    assert ratio == pytest.approx(0.4, abs=0.05)


# 2) HDR highlights ---------------------------------------------------------------------------------------------------

def test_hdr_specular_above_white_is_not_darkened_or_clipped_across_the_round_trip():
    peak = hdr_color.TRANSFERS["pq"].headroom
    assert peak > 4.0
    face, plate = _skin(3), _skin(4)
    face[60:70, 60:70] = (2.5, 3.0, 3.5)                  # sweat sheen / rim light above diffuse white
    plate[40:90] *= 0.5                                   # ... sitting inside a cast shadow
    out = shading_ratio_transfer(face, plate, np.ones((SIZE, SIZE), bool), np.ones((SIZE, SIZE), np.float32),
                                 peak=peak)
    sheen = out[62:68, 62:68]
    assert sheen.min() > 1.0                                                # unclipped
    np.testing.assert_allclose(sheen - 0.9 * 0.5, face[62:68, 62:68] - 0.9, atol=0.05)   # only the diffuse dimmed
    view = hdr_color.linear_to_view(out, peak)
    assert view[62:68, 62:68].max() < 255.0 and np.ptp(view[62:68, 62:68, 0]) > 0.0     # rolled off, not flat
    np.testing.assert_allclose(hdr_color.view_to_linear(view, peak), out, rtol=2e-3, atol=2e-5)


def test_sdr_view_round_trip_is_the_identity_so_no_curve_is_applied_twice():
    codes = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
    back = hdr_color.linear_to_view(hdr_color.view_to_linear(codes))
    np.testing.assert_array_equal(np.rint(back).astype(np.uint8), codes)


# 3) lens MTF and grain -----------------------------------------------------------------------------------------------

def _texture(seed, shape=(200, 200)):
    rng = np.random.default_rng(seed)
    detail = cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), 1.0) * 60
    return np.clip(np.stack([detail * .8 + 110, detail + 135, detail * 1.1 + 170], axis=-1), 0, 255)


def _energy(image):
    gray = cv2.cvtColor(np.asarray(image, np.float32), cv2.COLOR_BGR2GRAY)[8:-8, 8:-8]
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def test_blurred_noisy_plate_degrades_the_swap_mtf_and_noise_within_ten_percent():
    rng = np.random.default_rng(9)
    source = _texture(5)                                                    # sharp, clean swap
    target = cv2.GaussianBlur(_texture(6), (0, 0), 1.6) + rng.normal(0, 3.0, (200, 200, 3)).astype(np.float32)
    skin = np.ones((200, 200), bool)
    out = camera_match(source, target, skin, ~skin, acuity=1.0, grain=1.0, seed=7, lens=True)
    assert _energy(out) / _energy(target) == pytest.approx(1.0, abs=0.10)
    inner = (slice(8, -8), slice(8, -8))
    assert noise_sigma(out[inner]) / noise_sigma(target[inner]) == pytest.approx(1.0, abs=0.10)
    assert _energy(source) > 2 * _energy(target)                            # the gap was real


def test_grain_follows_the_plates_brightness_curve():
    rng = np.random.default_rng(3)
    source = np.full((160, 240, 3), 180, np.float32)
    source[:, :120] = 60
    sigma = np.where(np.arange(240) < 120, 6.0, 2.0)[None, :, None]       # shadows noisier than highlights
    target = (source + rng.standard_normal(source.shape) * sigma).astype(np.float32)
    skin = np.ones(source.shape[:2], bool)
    out = camera_match(source, target, skin, ~skin, acuity=0.0, grain=1.0, seed=11, lens=True)
    for half in (slice(10, 100), slice(140, 230)):
        assert noise_sigma(out[10:-10, half]) / noise_sigma(target[10:-10, half]) == pytest.approx(1.0, abs=0.10)


def test_lateral_chromatic_aberration_of_the_plate_is_given_to_the_paste():
    base = _texture(8, (160, 160))
    plate = base.copy()
    plate[..., 2] = cv2.warpAffine(base[..., 2], np.float32([[1, 0, 1.0], [0, 1, 0.5]]), (160, 160),
                                   borderMode=cv2.BORDER_REFLECT)
    where = np.zeros((160, 160), bool)
    where[20:140, 20:140] = True
    wanted = lateral_shift(plate, where)[1]
    assert np.hypot(*wanted) > 0.8
    got = lateral_shift(_chromatic(base, plate, where), where)[1]
    np.testing.assert_allclose(got, wanted, atol=0.15)


# undertone ----------------------------------------------------------------------------------------------------------

def test_undertone_meets_a_warmer_neck_at_the_seam_and_leaves_the_interior_alone():
    from roop.light_harmonizer import undertone_continuity

    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    alpha = (((xx - 128) / 80.0) ** 2 + ((yy - 120) / 100.0) ** 2 <= 1).astype(np.float32)
    labels = np.ones((SIZE, SIZE), np.uint8)
    labels[yy > 215] = 14                                                       # neck below the jaw
    face = np.full((SIZE, SIZE, 3), (120, 140, 180), np.float32)
    plate = face.copy()
    plate[alpha < 0.5] = (95, 135, 200)                                         # warmer, redder outside the matte
    out = undertone_continuity(face, plate, alpha, labels)
    lab = lambda x: cv2.cvtColor(np.float32(x)[None, None] / 255, cv2.COLOR_BGR2Lab)[0, 0]
    seam, centre, ring = lab(out[212, 128]), lab(out[120, 128]), lab(plate[235, 128])
    before = lab(face[212, 128])
    assert abs(seam[1] - ring[1]) < abs(before[1] - ring[1]) - 2              # a* moved toward the neck
    assert abs(seam[0] - before[0]) < 0.5                                       # lightness untouched
    np.testing.assert_allclose(centre, lab(face[120, 128]), atol=0.5)          # interior keeps its grade


# catchlights ---------------------------------------------------------------------------------------------------------

def test_catchlight_is_added_where_the_plate_has_it_and_never_doubled():
    face = np.full((64, 64, 3), 0.05, np.float32)
    plate = face.copy()
    plate[30:33, 40:43] = 0.9
    weight = np.zeros((64, 64), np.float32)
    weight[20:44, 28:56] = 1.0
    out = transfer_catchlights(face, plate, weight)
    assert out[31, 41].min() > 0.5 and np.abs(out[:, :28] - face[:, :28]).max() == 0
    again = transfer_catchlights(out, plate, weight)
    assert np.abs(again - out).max() < 0.05


# 4) lip-sync custody -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("lipsync_model", ["musetalk", "wav2lip"])
def test_active_lipsync_cleanly_yields_inner_mouth_dental_preserve(lipsync_model):
    options = SimpleNamespace(inner_mouth_dental_preserve=True)
    active = SimpleNamespace(lipsync_enabled=True, lipsync_model=lipsync_model, mouth_custody_fallback="")
    idle = SimpleNamespace(lipsync_enabled=False, lipsync_model=lipsync_model)
    silent = SimpleNamespace(lipsync_enabled=True, lipsync_model=lipsync_model, mouth_custody_fallback="no audio")
    preserve = frozenset({"inner_mouth", "hair"})
    assert mouth_custody.dental_preserve(preserve, options, active) == {"hair"}
    assert mouth_custody.dental_preserve(preserve, options, idle) == preserve
    assert mouth_custody.dental_preserve(preserve, options, silent) == preserve    # no audio: the plate mouth again
    ones = np.ones((SIZE, SIZE), np.float32)
    labels = np.ones((SIZE, SIZE), np.uint8)
    labels[150:172, 108:150] = 11                                                     # teeth / tongue / gums
    kept = build_mask(ones, labels, ones, preserve=mouth_custody.dental_preserve(preserve, options, idle))
    handed = build_mask(ones, labels, ones, preserve=mouth_custody.dental_preserve(preserve, options, active))
    assert kept.final_alpha[161, 129] < 0.05 and handed.final_alpha[161, 129] > 0.95


# defaults and cost ---------------------------------------------------------------------------------------------------

def test_stage5_flags_default_on_in_all_four_contracts():
    from settings import Settings

    app = Path(__file__).resolve().parents[1]
    yaml_defaults = yaml.safe_load((app / "default_config.yaml").read_bytes())
    schema = json.loads((app / "settings.schema.json").read_bytes())["settings"]
    defaults = Settings(str(app / "default_config.yaml"))
    options = ProcessOptions({}, 1, .8, "all", 0, None, None, 1, 256, False, False)
    assert len(STAGE5_FLAGS) == 6
    for key in STAGE5_FLAGS:
        assert yaml_defaults[key] is schema[key]["default"] is getattr(defaults, key) is getattr(options, key) is True


def _per_call_ms(fn, repeats=15):
    fn()
    best = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best.append(time.perf_counter() - start)
    return 1000 * float(np.median(best))


def test_stage5_cost_per_face_is_measured_on_the_cpu_compositor():
    """The Stage 4 compositor is host-side (CUDA_EXECUTION_POLICY.md, Stage 12): Stage 5 adds no GPU work and no
    transfer, so its budget is CPU time on a 512 crop + a ~300 px paste ROI. Reported, and bounded loosely
    against a background/EcoQoS-throttled run; the measured number is in docs/CHANGELOG.md."""
    rng = np.random.default_rng(1)
    face = np.clip(_texture(1, (512, 512)) + rng.normal(0, 1, (512, 512, 3)), 0, 255).astype(np.uint8)
    plate = np.clip(_texture(2, (512, 512)) + rng.normal(0, 3, (512, 512, 3)), 0, 255).astype(np.uint8)
    bundle = _bundle()
    kps = np.array([[180, 220], [330, 220], [256, 300], [200, 380], [312, 380]], np.float32)
    settings = _settings(stage4_lighting_strength=.6, dynamic_detail_strength=.35)
    off = SimpleNamespace(**{key: False for key in STAGE5_FLAGS})
    grade = [_per_call_ms(lambda o=o: crop_grade(face, plate, bundle, bundle.final_alpha, kps, settings, options=o))
             for o in (off, ALL_ON)]
    roi_p, roi_t = face[100:400, 100:400].astype(np.float32), plate[100:400, 100:400].astype(np.float32)
    skin = np.ones((300, 300), bool)
    lens = [_per_call_ms(lambda l=l: camera_match(roi_p, roi_t, skin, ~skin, acuity=.65, grain=1.0, seed=3, lens=l))
            for l in (False, True)]
    added = (grade[1] - grade[0]) + (lens[1] - lens[0])
    print(f"\n[stage5 cost] crop_grade {grade[0]:.2f} -> {grade[1]:.2f} ms, camera_match {lens[0]:.2f} -> "
          f"{lens[1]:.2f} ms; Stage 5 adds {added:.2f} ms CPU per face, 0 GPU ms")
    assert added < 60.0
